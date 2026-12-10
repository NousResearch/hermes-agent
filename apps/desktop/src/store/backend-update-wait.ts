/**
 * Live active-work wait state for backend updates (`HADESK-425`).
 *
 * Kept separate from `store/updates.ts` so pre-flight inspection, structured
 * active-work rows, cancel/force tracking, and statusbar hints stay cohesive
 * without adding branching to the core apply loop.
 */

import { atom } from 'nanostores'

import { type ResolvedOwner, resolveOwnerNow } from '@/api/client'
import type { HermesConnection } from '@/global'
import { cancelHermesUpdate, getUpdateActiveWork } from '@/hermes'
import { errorMessageText } from '@/lib/error-page-text'
import { isMissingRestEndpoint } from '@/lib/gateway-rpc'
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
  preflightError: string | null
  preflightInstallPending: boolean
  preflightOwner: ResolvedOwner | null
  preflightOwnerMode: BackendUpdateOwnerMode
}

// mode alone can't tell two remote backends apart — switching directly from
// remote profile A to remote profile B leaves mode === 'remote' both times.
// Key on the actual backend target so a target change re-checks even when
// the mode doesn't. Pooled profiles share a baseUrl, so the profile joins
// the key: backend requests carry the active profile for gateway routing
// and its own update-check cache.
export function connectionKey(conn: HermesConnection | null): string {
  if (conn?.mode !== 'remote') {
    return String(conn?.mode)
  }

  return conn.profile ? `remote:${conn.baseUrl}:${conn.profile}` : `remote:${conn.baseUrl}`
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
  preflightError: null,
  preflightInstallPending: false,
  preflightOwner: null,
  preflightOwnerMode: null
}

export const $backendUpdateWait = atom<BackendUpdateWaitState>(INITIAL_WAIT)

// Incremented whenever the user explicitly cancels a waiting update so the
// active poll loop exits quietly instead of painting a false error modal.
let cancelGeneration = 0
// Incremented whenever a wait session resets, retires, or switches action ID so
// a late Cancel response from a retired run can never clobber a subsequent retry.
let waitSessionGeneration = 0

export function backendWaitCancelGeneration(): number {
  return cancelGeneration
}

export function bumpBackendWaitCancelGeneration(): number {
  cancelGeneration += 1

  return cancelGeneration
}

export function setBackendUpdateWaitOwner(owner: ResolvedOwner | null, ownerMode: BackendUpdateOwnerMode): void {
  const current = $backendUpdateWait.get()

  if (owner !== null) {
    waitSessionGeneration += 1
    pendingCancelPromise = null
    pendingCancelSession = null
  }

  $backendUpdateWait.set({ ...current, owner, ownerMode })
}

export function setBackendUpdateActionId(actionId: string | null): void {
  const current = $backendUpdateWait.get()

  if (current.actionId === actionId) {
    return
  }

  if (current.actionId && actionId && current.actionId !== actionId) {
    waitSessionGeneration += 1
    pendingCancelPromise = null
    pendingCancelSession = null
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

  waitSessionGeneration += 1
  cancelPendingExitActionId = null
  $backendUpdateWait.set({
    ...INITIAL_WAIT,
    preflightWork: options?.keepPreflight ? current.preflightWork : [],
    preflightError: options?.keepPreflight ? current.preflightError : null,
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
    !current.preflightError &&
    !current.preflightInstallPending &&
    !current.preflightOwner
  ) {
    return
  }

  $backendUpdateWait.set({
    ...current,
    preflightWork: [],
    preflightLoading: false,
    preflightError: null,
    preflightInstallPending: false,
    preflightOwner: null,
    preflightOwnerMode: null
  })
}

function parseWaitRemainingSeconds(waitingForIdle: boolean, raw: unknown): number | null {
  return waitingForIdle && typeof raw === 'number' && Number.isFinite(raw)
    ? Math.max(0, Math.round(raw))
    : null
}

export function ingestBackendWaitStatus(status: ActionStatusResponse): void {
  const current = $backendUpdateWait.get()

  // Pin the followed action ID: if another tab replaced this action with a newer
  // one between polls, retire our controls and any observed-cancel state rather
  // than letting them bleed onto the replacement action.
  if (current.actionId && status.action_id && status.action_id !== current.actionId) {
    waitSessionGeneration += 1
    cancelPendingExitActionId = null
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

  const cancelling = Boolean(status.cancelling)
  const waitingForIdle = !cancelling && Boolean(status.running && status.waiting_for_idle)
  const canCancel = !cancelling && Boolean(status.running && status.can_cancel)
  const waitRemainingS = parseWaitRemainingSeconds(waitingForIdle, status.wait_remaining_s)
  const activeWork = Array.isArray(status.active_work) ? status.active_work : []
  const followedActionId = current.actionId ?? status.action_id ?? null

  if (cancelling) {
    // Scope the observed cross-tab cancel to this exact followed action ID so it
    // never bleeds into a replacement or later update in the same window.
    cancelPendingExitActionId = followedActionId ?? '__active__'
  }

  $backendUpdateWait.set({
    ...current,
    waitingForIdle,
    canCancel,
    cancelling: cancelling || current.cancelling,
    waitRemainingS,
    activeWork,
    actionId: followedActionId,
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

export interface BackendPreflightResult {
  status: 'ok' | 'unsupported' | 'error'
  items: readonly UpdateActiveWorkUnit[]
  error?: string
}

export function buildEverythingExcludeIds(
  connectionId: string | null | undefined,
  ownerMode: BackendUpdateOwnerMode
): string[] {
  const excludeIds = ['local']
  if (ownerMode === 'remote' && connectionId && !excludeIds.includes(connectionId)) {
    excludeIds.push(connectionId)
  }
  return excludeIds
}

export async function refreshBackendUpdatePreflight(
  owner?: ResolvedOwner,
  ownerMode?: BackendUpdateOwnerMode
): Promise<BackendPreflightResult> {
  const seq = ++preflightRequestSeq
  const resolvedOwner = owner ?? resolveOwnerNow()
  const resolvedMode = ownerMode ?? $connection.get()?.mode ?? null
  $backendUpdateWait.set({
    ...$backendUpdateWait.get(),
    preflightLoading: true,
    preflightWork: [],
    preflightError: null,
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
        preflightError: null,
        preflightOwner: resolvedOwner,
        preflightOwnerMode: resolvedMode
      })
    }

    return { status: 'ok', items }
  } catch (error) {
    if (isMissingRestEndpoint(error)) {
      if (seq === preflightRequestSeq) {
        $backendUpdateWait.set({
          ...$backendUpdateWait.get(),
          preflightLoading: false,
          preflightWork: [],
          preflightError: null,
          preflightOwner: resolvedOwner,
          preflightOwnerMode: resolvedMode
        })
      }

      return { status: 'unsupported', items: [] }
    }

    const message = errorMessageText(error)

    if (seq === preflightRequestSeq) {
      $backendUpdateWait.set({
        ...$backendUpdateWait.get(),
        preflightLoading: false,
        preflightWork: [],
        preflightError: message,
        preflightOwner: resolvedOwner,
        preflightOwnerMode: resolvedMode
      })
    }

    return { status: 'error', items: [], error: message }
  }
}

type CancelBackendUpdateResult = { ok: boolean; pendingExit?: boolean; error?: string; stale?: boolean }

let pendingCancelPromise: Promise<CancelBackendUpdateResult> | null = null
let pendingCancelSession: number | null = null
let cancelPendingExitActionId: string | null = null

export function isBackendCancelPendingExit(actionId?: string | null): boolean {
  if (cancelPendingExitActionId === null) {
    return false
  }

  if (!actionId || cancelPendingExitActionId === '__active__') {
    return true
  }

  return cancelPendingExitActionId === actionId
}

export function hasCancelledActionMarker(lines: readonly string[] | undefined, actionId?: string | null): boolean {
  if (!actionId || !Array.isArray(lines)) {
    return false
  }

  return lines.some(line => line.includes('=== hermes-update cancelled ') && line.includes(` ${actionId} ===`))
}

export function hasObservedBackendCancel(
  observed: boolean,
  actionId?: string | null,
  cancelled?: boolean,
  lines?: readonly string[]
): boolean {
  return Boolean(cancelled) || observed || isBackendCancelPendingExit(actionId) || hasCancelledActionMarker(lines, actionId)
}

export function clearBackendCancelPendingExit(): void {
  cancelPendingExitActionId = null
}

export async function awaitPendingBackendCancel(): Promise<boolean> {
  if (cancelPendingExitActionId !== null) {
    return true
  }

  const pending = pendingCancelPromise

  if (!pending) {
    return false
  }

  const outcome = await pending.catch(() => ({ ok: false }))

  return Boolean(outcome?.ok)
}

export function requestCancelBackendUpdate(
  owner?: ResolvedOwner,
  actionId?: string
): Promise<CancelBackendUpdateResult> {
  const current = $backendUpdateWait.get()
  const capturedSession = waitSessionGeneration

  if (current.cancelling) {
    if (pendingCancelPromise && pendingCancelSession === capturedSession) {
      return pendingCancelPromise
    }

    const activePending = cancelPendingExitActionId !== null

    return Promise.resolve({ ok: activePending, pendingExit: activePending })
  }

  const targetOwner = owner ?? current.owner ?? undefined
  const targetActionId = actionId ?? current.actionId ?? undefined
  const isCurrentSession = (): boolean =>
    waitSessionGeneration === capturedSession &&
    (!targetActionId || $backendUpdateWait.get().actionId === targetActionId)

  $backendUpdateWait.set({ ...current, cancelling: true, cancelError: null })

  const run: Promise<CancelBackendUpdateResult> = (async () => {
    try {
      const response = await cancelHermesUpdate(
        targetOwner || targetActionId ? { owner: targetOwner, actionId: targetActionId } : undefined
      )

      if (!isCurrentSession()) {
        // The run that started this Cancel already retired or was replaced: never mutate
        // shared wait state or cancelGeneration, while still reporting whether the server
        // accepted cancel to any caller awaiting `awaitPendingBackendCancel()`.
        return { ok: Boolean(response?.cancelled), pendingExit: Boolean(response?.pending_exit), stale: true }
      }

      if (response?.cancelled && response.pending_exit) {
        // Cancel won the gate, but the updater is still rolling back gateways: suppress follow-up
        // legs immediately and keep polling until this exact action exits.
        cancelPendingExitActionId = targetActionId ?? '__active__'
        $backendUpdateWait.set({ ...$backendUpdateWait.get(), cancelling: true, canCancel: false })

        return { ok: true, pendingExit: true }
      }

      if (response?.cancelled) {
        cancelPendingExitActionId = null
        bumpBackendWaitCancelGeneration()
        resetBackendUpdateWait()

        return { ok: true, pendingExit: false }
      }

      $backendUpdateWait.set({ ...$backendUpdateWait.get(), cancelling: false })

      return { ok: false }
    } catch (error) {
      if (!isCurrentSession()) {
        return { ok: false, stale: true }
      }

      // A proxy in front of the gateway (Cloudflare, a load balancer, a tunnel that is
      // mid-restart) answers with its own HTML page: show the status, never the markup.
      const message = errorMessageText(error)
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
      pendingCancelSession = null
    }
  })

  pendingCancelPromise = run
  pendingCancelSession = capturedSession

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
