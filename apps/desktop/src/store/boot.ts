import { atom, computed } from 'nanostores'

import type { DesktopBootProgress, UpdateHoldWire } from '@/global'
import { translateNow } from '@/i18n'
import { bootReadyCopy, bootStepCopy } from '@/lib/boot-copy'
import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'

import { decodeSshGatewayAttachIpcMessage } from '../../../shared/src/ssh-gateway-attach-errors'

export interface DesktopBootState extends DesktopBootProgress {
  visible: boolean
}

const INITIAL_BOOT_STATE: DesktopBootState = {
  error: null,
  fakeMode: false,
  message: bootStepCopy('startingHermesDesktop'),
  phase: 'renderer.init',
  progress: 2,
  running: true,
  timestamp: Date.now(),
  visible: true
}

export const $desktopBoot = atom<DesktopBootState>(INITIAL_BOOT_STATE)

// Boot stage timings go to the local desktop.log only, so a slow boot shows
// whether the client or the server owned the gap (#162846).
let bootLogAttemptStart = Date.now()
let bootLogPhaseStart = bootLogAttemptStart
let bootLogSessionsLogged = false

function logBootTiming(label: string) {
  const now = Date.now()

  // Diagnostics only: a failing log bridge must never change boot.
  try {
    window.hermesDesktop?.logLine?.(`[boot] ${label} +${now - bootLogPhaseStart}ms (${now - bootLogAttemptStart}ms)`)
  } catch {
    // ignore
  }

  bootLogPhaseStart = now
}

$desktopBoot.listen((next, previous) => {
  if (next.phase === previous.phase) {
    return
  }

  // A retry, or a boot that starts again after ready, is a new attempt.
  if (next.phase === 'renderer.boot.retry' || previous.phase === 'renderer.ready') {
    bootLogAttemptStart = Date.now()
    bootLogSessionsLogged = false
  }

  logBootTiming(next.phase)
})

/** Log once per boot attempt when the first session list load settles. */
export function markDesktopBootSessionsLoaded() {
  if (!bootLogSessionsLogged) {
    bootLogSessionsLogged = true
    logBootTiming('sessions.first-load')
  }
}

/** This launch is still bringing Hermes up. Nothing was connected yet, so nothing is reconnecting. */
export const $hermesStarting = computed($desktopBoot, boot => boot.running && !boot.error)

/** The start is waiting for the plugin dependency rebuild an app update needs (minutes, not seconds). */
export const $preparingPlugins = computed(
  $desktopBoot,
  boot => boot.running && boot.phase === 'backend.plugin-dependencies'
)

/** Main's bounded plugin steps before the gateway starts: they do not consume a connection budget. */
export function isPluginPreflightPhase(phase: string): boolean {
  return phase === 'backend.default-plugins' || phase === 'backend.plugin-dependencies'
}

/** A Webapp tab whose sign-in ended: the sign-in view covers it until it signs in again. */
export const $webappSignedOut = computed($desktopBoot, boot => Boolean(boot.error?.includes(WEBAPP_LAUNCH_REQUIRED)))

function clampProgress(value: number) {
  if (!Number.isFinite(value)) {
    return 0
  }

  return Math.max(0, Math.min(100, Math.round(value)))
}

export function applyDesktopBootProgress(progress: DesktopBootProgress) {
  const current = $desktopBoot.get()
  const nextProgress = clampProgress(progress.progress)
  const mergedProgress = progress.running ? Math.max(current.progress, nextProgress) : nextProgress

  // Don't let a late progress event (error: null) clobber a previously-set
  // boot failure — failDesktopBoot is terminal for this boot cycle.
  const error = progress.error ?? (current.running ? null : current.error)
  // The kind belongs to the error it came with.
  const errorKind =
    progress.errorKind !== undefined ? progress.errorKind : error === current.error ? current.errorKind : null

  $desktopBoot.set({
    ...current,
    ...progress,
    error,
    errorKind,
    progress: mergedProgress,
    visible: progress.running || mergedProgress < 100 || Boolean(error)
  })
}

/** The blocked-update screen's hold alone, outside the boot steps (R8 M6). */
export function applyDesktopUpdateHold(hold: UpdateHoldWire | null) {
  $desktopBoot.set({ ...$desktopBoot.get(), updateHold: hold })
}

export function setDesktopBootStep(step: {
  phase: string
  message: string
  progress: number
  running?: boolean
  fakeMode?: boolean
  error?: string | null
}) {
  const current = $desktopBoot.get()
  applyDesktopBootProgress({
    error: step.error ?? null,
    fakeMode: step.fakeMode ?? current.fakeMode,
    message: step.message,
    phase: step.phase,
    progress: step.progress,
    running: step.running ?? true,
    timestamp: Date.now()
  })
}

/**
 * Re-arm the boot overlay for an automatic bounded retry of a failed REMOTE
 * boot (#82679). Unlike setDesktopBootStep — whose null `error` intentionally
 * cannot clear a latched failure — this explicitly lifts the error so the
 * overlay shows the retry status instead of the terminal failure surface
 * while the retry is in flight. failDesktopBoot() re-latches when the
 * bounded retries are exhausted.
 */
export function resumeDesktopBootForRetry(message: string) {
  const current = $desktopBoot.get()
  $desktopBoot.set({
    ...current,
    error: null,
    message,
    phase: 'renderer.boot.retry',
    running: true,
    timestamp: Date.now(),
    visible: true
  })
}

export function completeDesktopBoot(message = bootReadyCopy()) {
  const current = $desktopBoot.get()
  $desktopBoot.set({
    ...current,
    error: null,
    message,
    phase: 'renderer.ready',
    progress: 100,
    running: false,
    timestamp: Date.now(),
    visible: false
  })
}

/**
 * Latch the boot failure. An SSH gateway attach failure keeps its kind (passed in, tagged on an
 * IPC rejection's message, or already set by main for this same error) so the startup screen
 * shows the gateway's own reason; any other error clears a kind left from an earlier failure.
 */
export function failDesktopBoot(rawMessage: string, errorKind?: null | string) {
  const current = $desktopBoot.get()
  const tagged = decodeSshGatewayAttachIpcMessage(rawMessage)
  const message = tagged?.message ?? rawMessage
  const kind = errorKind ?? tagged?.kind ?? (message === current.error ? current.errorKind : null) ?? null
  $desktopBoot.set({
    ...current,
    error: message,
    errorKind: kind,
    message: translateNow('boot.desktopBootFailedWithMessage', message),
    phase: 'renderer.error',
    progress: clampProgress(current.progress),
    running: false,
    timestamp: Date.now(),
    visible: true
  })
}

let bootRetryHandler: (() => void) | null = null

export function registerBootRetry(handler: () => void): () => void {
  bootRetryHandler = handler

  return () => {
    if (bootRetryHandler === handler) {
      bootRetryHandler = null
    }
  }
}

export function triggerInPlaceBootRetry(): boolean {
  if (!bootRetryHandler) {
    return false
  }

  bootRetryHandler()

  return true
}
