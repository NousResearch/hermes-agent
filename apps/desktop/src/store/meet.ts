import { atom } from 'nanostores'

import type { MeetingAudioReadiness } from '@/app/meet/audio-readiness'
import {
  type CaptureStopReason,
  createLocalCaptureController,
  type LocalCaptureSnapshot,
  type QuietWatchSnapshot
} from '@/app/meet/local-capture'
import {
  $meetQuietWatch,
  quietWatchConfig,
  type QuietWatchSettings,
  resetMeetQuietWatch
} from '@/app/meet/quiet-watch'
import type { HermesConnection } from '@/global'
import { hermesApi } from '@/hermes'
import { isRemoteGateway } from '@/lib/media'
import { type MeetInventory, meetInventoryFromRoutes, type MeetRoutesResponse } from '@/lib/meet-modes'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

/**
 * Backend meeting inventory (installed capture plugins, guaranteed-local
 * transcription). `null` until a backend reports it, which keeps every
 * capture route off; typed notes need nothing from it.
 */
export const $meetInventory = atom<MeetInventory | null>(null)

export function setMeetInventory(inventory: MeetInventory | null): void {
  $meetInventory.set(inventory)
}

// The latest inventory request: only its answer may land, and only while the
// gateway it was asked of is still the connected one.
let inventoryRequest: { profile: string; gateway: string } | null = null

/**
 * Read-only `GET /api/meetings/routes` for `profile`. Any failure (older
 * backend, 404, network) leaves the inventory `null`, so capture stays off.
 * A newer request, or a gateway switch, drops a slower answer. Never
 * installs, enables or starts anything.
 */
export async function loadMeetInventory(profile: string): Promise<void> {
  const request = { profile, gateway: meetGatewayIdentity($connection.get()) }
  const current = () => inventoryRequest === request && sameMeetOwner(request, currentMeetOwner())

  inventoryRequest = request
  $meetInventory.set(null)

  try {
    const response = await hermesApi<MeetRoutesResponse>({ path: '/api/meetings/routes', profile })

    if (current()) {
      $meetInventory.set(meetInventoryFromRoutes(response, $connection.get()?.mode === 'local' && !isRemoteGateway()))
    }
  } catch {
    if (current()) {
      $meetInventory.set(null)
    }
  }
}

// The routed profile can change on a shared socket without a new connection.
export function clearMeetInventory(): void {
  inventoryRequest = null
  $meetInventory.set(null)
}

$activeGatewayProfile.listen(clearMeetInventory)

// Invalidate immediately. Only an open dialog for the new owner may request routes.
$connection.listen(connection => {
  if (inventoryRequest && meetGatewayIdentity(connection) !== inventoryRequest.gateway) {
    clearMeetInventory()
  }
})

/**
 * Who owns Meet notes and recordings: the agent profile AND the gateway it was
 * reached through. The same profile name on another gateway is a different
 * owner, so a reconnect elsewhere never inherits a recording or notes.
 */
export interface MeetOwner {
  profile: string
  gateway: string
}

/** Stable identity of the connected gateway; `''` when disconnected. */
export function meetGatewayIdentity(connection: HermesConnection | null | undefined): string {
  if (!connection) {
    return ''
  }

  return `${connection.mode ?? 'unknown'}|${connection.remoteIdentity || connection.baseUrl || ''}`
}

export function currentMeetOwner(): MeetOwner {
  return { profile: $activeGatewayProfile.get(), gateway: meetGatewayIdentity($connection.get()) }
}

export function meetOwnerKey(owner: MeetOwner): string {
  return `${owner.profile}\u0000${owner.gateway}`
}

export function sameMeetOwner(a: MeetOwner, b: MeetOwner): boolean {
  return a.profile === b.profile && a.gateway === b.gateway
}

/**
 * Typed in-person notes, keyed by the owner (profile + gateway) that started
 * them. In memory only: never persisted, never sent. A different owner cannot
 * read another owner's notes.
 */
export interface MeetNotes {
  owner: MeetOwner
  text: string
}

export const $meetNotes = atom<MeetNotes | null>(null)

export function startMeetNotes(owner: MeetOwner): void {
  const current = $meetNotes.get()

  if (current && sameMeetOwner(current.owner, owner)) {
    return
  }

  $meetNotes.set({ owner, text: '' })
}

/** Refuses (returns false) when `owner` is not the notes' owner. */
export function updateMeetNotes(owner: MeetOwner, text: string): boolean {
  const current = $meetNotes.get()

  if (!current || !sameMeetOwner(current.owner, owner)) {
    return false
  }

  $meetNotes.set({ owner, text })

  return true
}

export function discardMeetNotes(): void {
  $meetNotes.set(null)
}

// ---------------------------------------------------------------------------
// In-memory mic recording (in person only)
//
// The recorder itself is the WORK-038 local capture controller; this store
// only binds one recording to its owner, stops it on every lifecycle edge and
// throws it away on dismiss. Audio stays in renderer memory: there is no
// transcription, no upload and no inference, and nothing here talks to STT.
// ---------------------------------------------------------------------------

export type MeetRecorderState = 'starting' | 'recording' | 'paused' | 'stopped' | 'failed'

export interface MeetRecorderSnapshot {
  state: MeetRecorderState
  /** Audio captured so far, excluding paused time. */
  elapsedMs: number
  /** Bytes held in memory. */
  bytes: number
  mimeType: null | string
  /** Local `blob:` URL of the finished clip, only once `stopped`. */
  playbackUrl: null | string
  error: null | string
  /** Why the recorder ended the take on its own, if it did. */
  stopReason: MeetStopCause | null
  /** Opt-in quiet watch chosen before Start; absent/`null` when off. */
  quiet?: QuietWatchSnapshot | null
}

/** What the Meet card needs from a recorder. Every method is user-initiated. */
export interface MeetRecorderController {
  /** Resolves false when the recorder refused (no consent/readiness, mic error). */
  start(readiness: MeetingAudioReadiness, quiet?: QuietWatchSettings | null): Promise<boolean>
  pause(): void
  /** Restart the quiet timer; a no-op without a quiet watch. */
  keepRecording?(): void
  resume(): void
  stop(): Promise<void>
  /** Stops if needed and drops every buffered byte. */
  discard(): void
  getSnapshot(): MeetRecorderSnapshot
  subscribe(listener: (snapshot: MeetRecorderSnapshot) => void): () => void
}

export type MeetRecorderFactory = () => MeetRecorderController

/** Registered recorder factory; `null` keeps the mic row off with its reason. */
export const $meetRecorderFactory = atom<MeetRecorderFactory | null>(null)

export function registerMeetRecorder(factory: MeetRecorderFactory | null): void {
  $meetRecorderFactory.set(factory)
}

/** Why a recording stopped without the stop button. Nothing ever resumes it. */
export type MeetStopCause =
  | 'user'
  | 'hidden'
  | 'sleep'
  | 'owner-changed'
  | 'disconnected'
  | 'device-ended'
  | 'limit'
  | 'silence'
  | 'failed'

export interface MeetRecording {
  owner: MeetOwner
  snapshot: MeetRecorderSnapshot
  stopCause: MeetStopCause | null
  startedAt: number
}

export const $meetRecording = atom<MeetRecording | null>(null)

/** One-line notice after a recording was thrown away by closing the dialog. */
export const $meetNotice = atom<'recording-discarded' | null>(null)

let activeController: MeetRecorderController | null = null
const discardHooks: (() => void)[] = []
let teardown: (() => void) | null = null

function patchRecording(update: Partial<MeetRecording>): void {
  const current = $meetRecording.get()

  if (current) {
    $meetRecording.set({ ...current, ...update })
  }
}

function isLive(state: MeetRecorderState | undefined): boolean {
  return state === 'starting' || state === 'recording' || state === 'paused'
}

/** Stops a live recording, recording why. Never resumes or restarts it. */
export async function stopMeetRecording(cause: MeetStopCause = 'user'): Promise<void> {
  const current = $meetRecording.get()

  if (!current || !activeController || !isLive(current.snapshot.state)) {
    return
  }

  // The first cause wins; a later edge during the same stop does not relabel it.
  patchRecording({ stopCause: current.stopCause ?? cause })
  await activeController.stop()
}

function watchLifecycle(owner: MeetOwner): () => void {
  const offs: (() => void)[] = []
  const stopFor = (cause: MeetStopCause) => void stopMeetRecording(cause)

  if (typeof document !== 'undefined') {
    const onVisibility = () => document.visibilityState === 'hidden' && stopFor('hidden')
    const onFreeze = () => stopFor('sleep')

    document.addEventListener('visibilitychange', onVisibility)
    document.addEventListener('freeze', onFreeze)
    offs.push(() => {
      document.removeEventListener('visibilitychange', onVisibility)
      document.removeEventListener('freeze', onFreeze)
    })
  }

  if (typeof window !== 'undefined') {
    const onPageHide = () => stopFor('hidden')

    window.addEventListener('pagehide', onPageHide)
    offs.push(() => window.removeEventListener('pagehide', onPageHide))
    const desktop = window.hermesDesktop
    // Main's powerMonitor `suspend`/`lock-screen`: release the mic as the
    // episode starts, not on the way back.
    const offSuspend = desktop?.onPowerSuspend?.(() => stopFor('sleep'))
    // Presence also reports a lock the OS idle poll notices without an event.
    const offPresence = desktop?.presence?.onChange(snapshot => {
      if (snapshot.locked || snapshot.suspended) {
        stopFor('sleep')
      }
    })
    // A wake or unlock with the mic still open (an older preload without the
    // suspend push) still ends it.
    const offResume = desktop?.onPowerResume?.(() => stopFor('sleep'))

    for (const off of [offSuspend, offPresence, offResume]) {
      if (off) {
        offs.push(off)
      }
    }
  }

  offs.push(
    $activeGatewayProfile.listen(profile => profile !== owner.profile && stopFor('owner-changed')),
    // A dropped socket schedules a reconnect but keeps the descriptor.
    $gatewayState.listen(state => (state === 'closed' || state === 'error') && stopFor('disconnected')),
    $connection.listen(connection => {
      const gateway = meetGatewayIdentity(connection)

      if (!gateway) {
        stopFor('disconnected')
      } else if (gateway !== owner.gateway) {
        stopFor('owner-changed')
      }
    })
  )

  return () => offs.forEach(off => off())
}

/**
 * Starts the in-memory mic recording for `owner`. Callers must have passed
 * `meetStartRefusal` (in-room, fresh consent, mic readiness) for the same
 * owner first; this refuses when no recorder is wired, one is already held,
 * or the owner drifted since the press.
 */
export async function startMeetRecording(owner: MeetOwner, readiness: MeetingAudioReadiness): Promise<boolean> {
  const factory = $meetRecorderFactory.get()

  if (!factory || $meetRecording.get() || !sameMeetOwner(owner, currentMeetOwner())) {
    return false
  }

  const controller = factory()
  // The quiet choice belongs to this Start only; the next take starts off.
  const quiet = $meetQuietWatch.get()
  resetMeetQuietWatch()

  activeController = controller
  $meetNotice.set(null)
  $meetRecording.set({ owner, snapshot: controller.getSnapshot(), stopCause: null, startedAt: Date.now() })

  const offSnapshot = controller.subscribe(snapshot => {
    if (activeController !== controller) {
      return
    }

    const current = $meetRecording.get()

    patchRecording({
      snapshot,
      stopCause:
        current?.stopCause ?? (snapshot.state === 'failed' ? 'failed' : null) ?? snapshot.stopReason ?? null
    })

    if (!isLive(snapshot.state)) {
      teardown?.()
      teardown = null
    }
  })

  // The snapshot subscription outlives the lifecycle watch so the stopped
  // clip still lands; discard drops both.
  discardHooks.push(offSnapshot)
  teardown = watchLifecycle(owner)

  let ok = false

  try {
    ok = await controller.start(readiness, quiet.enabled ? quiet : null)
  } catch (error) {
    patchRecording({ snapshot: { ...controller.getSnapshot(), state: 'failed', error: String(error) } })
  }

  if (!ok) {
    // A Stop pressed during the mic prompt already named the cause.
    patchRecording({ stopCause: $meetRecording.get()?.stopCause ?? 'failed' })
    teardown?.()
    teardown = null
  }

  return true
}

export function pauseMeetRecording(): void {
  if ($meetRecording.get()?.snapshot.state === 'recording') {
    activeController?.pause()
  }
}

/** Resume is only ever a user press on a paused recording, never automatic. */
export function resumeMeetRecording(): void {
  const current = $meetRecording.get()

  if (current?.snapshot.state === 'paused' && sameMeetOwner(current.owner, currentMeetOwner())) {
    activeController?.resume()
  }
}

/** "Keep recording" on the quiet warning: restarts the quiet timer, never resumes a pause. */
export function keepMeetRecording(): void {
  const current = $meetRecording.get()

  if (current && isLive(current.snapshot.state) && sameMeetOwner(current.owner, currentMeetOwner())) {
    activeController?.keepRecording?.()
  }
}

/** Drops the recording and every buffered byte. */
export function discardMeetRecording(): void {
  teardown?.()
  teardown = null
  discardHooks.splice(0).forEach(off => off())
  activeController?.discard()
  activeController = null
  $meetRecording.set(null)
}

/**
 * Closing the Meeting notes dialog throws the recording away (it was never
 * saved or sent) and leaves a notice for the next open.
 */
export function cleanupMeetOnDismiss(): void {
  resetMeetQuietWatch()

  if ($meetRecording.get()) {
    discardMeetRecording()
    $meetNotice.set('recording-discarded')
  }
}

// ---------------------------------------------------------------------------
// WORK-038 local capture controller → Meet recorder
// ---------------------------------------------------------------------------

const CAPTURE_STOP_CAUSE: Record<CaptureStopReason, MeetStopCause | null> = {
  user: 'user',
  disconnect: 'disconnected',
  hidden: 'hidden',
  'device-ended': 'device-ended',
  'owner-changed': 'owner-changed',
  silence: 'silence',
  limit: 'limit',
  'recorder-error': 'failed',
  discarded: null
}

function meetStateFromCapture(snapshot: LocalCaptureSnapshot): MeetRecorderState {
  switch (snapshot.status) {
    case 'recording':
    case 'paused':
    case 'stopped':
      return snapshot.status
    case 'error':
      return 'failed'
    case 'stopping':
      return 'recording'
    case 'idle':
      // An attempt stopped before the mic was granted ended with nothing kept.
      return snapshot.stopReason ? 'stopped' : 'starting'
    default:
      return 'starting'
  }
}

function meetSnapshotFromCapture(snapshot: LocalCaptureSnapshot): MeetRecorderSnapshot {
  const state = meetStateFromCapture(snapshot)

  return {
    state,
    elapsedMs: snapshot.elapsedMs,
    bytes: snapshot.bytes,
    mimeType: snapshot.mimeType,
    playbackUrl: snapshot.status === 'stopped' ? snapshot.playbackUrl : null,
    error: snapshot.error,
    stopReason: snapshot.stopReason ? CAPTURE_STOP_CAUSE[snapshot.stopReason] : null,
    quiet: snapshot.quiet
  }
}

/**
 * Meet recorder backed by the local capture controller: microphone only,
 * chunks held in renderer memory, playback through a local `blob:` URL. The
 * controller refuses on its own without consent and an in-person, mic-only,
 * heard readiness; consent here is the dialog's already-checked tick.
 */
export function localCaptureMeetRecorder(): MeetRecorderController {
  const capture = createLocalCaptureController()

  return {
    start: async (readiness, quiet) =>
      (await capture.start({ readiness, consent: true, quiet: quietWatchConfig(quiet) })).ok,
    pause: () => capture.pause(),
    keepRecording: () => capture.keepRecording(),
    resume: () => capture.resume(),
    stop: async () => capture.stop(),
    discard: () => capture.dispose(),
    getSnapshot: () => meetSnapshotFromCapture(capture.getSnapshot()),
    subscribe: listener => capture.subscribe(snapshot => listener(meetSnapshotFromCapture(snapshot)))
  }
}

if (typeof window !== 'undefined' && typeof MediaRecorder !== 'undefined') {
  registerMeetRecorder(localCaptureMeetRecorder)
}
