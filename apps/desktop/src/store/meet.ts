import { atom } from 'nanostores'

import type { MeetingAudioReadiness } from '@/app/meet/audio-readiness'
import { type CaptureStopReason, createLocalCaptureController, type LocalCaptureSnapshot } from '@/app/meet/local-capture'
import type { HermesConnection } from '@/global'
import { hermesApi } from '@/hermes'
import { isRemoteGateway } from '@/lib/media'
import { type MeetInventory, meetInventoryFromRoutes, type MeetRoutesResponse } from '@/lib/meet-modes'
import { $activeProfile } from '@/store/profile'
import { $connection } from '@/store/session'

/**
 * Backend meeting inventory (installed capture plugins, guaranteed-local
 * transcription). `null` until a backend reports it, which keeps every
 * capture route off; typed notes need nothing from it.
 */
export const $meetInventory = atom<MeetInventory | null>(null)

export function setMeetInventory(inventory: MeetInventory | null): void {
  $meetInventory.set(inventory)
}

/**
 * Read-only `GET /api/meetings/routes` for `profile`. Any failure (older
 * backend, 404, network) leaves the inventory `null`, so capture stays off.
 * Never installs, enables or starts anything.
 */
export async function loadMeetInventory(profile: string): Promise<void> {
  $meetInventory.set(null)

  try {
    const response = await hermesApi<MeetRoutesResponse>({ path: '/api/meetings/routes', profile })
    $meetInventory.set(meetInventoryFromRoutes(response, $connection.get()?.mode === 'local' && !isRemoteGateway()))
  } catch {
    $meetInventory.set(null)
  }
}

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
  return { profile: $activeProfile.get(), gateway: meetGatewayIdentity($connection.get()) }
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
}

/** What the Meet card needs from a recorder. Every method is user-initiated. */
export interface MeetRecorderController {
  /** Resolves false when the recorder refused (no consent/readiness, mic error). */
  start(readiness: MeetingAudioReadiness): Promise<boolean>
  pause(): void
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

  patchRecording({ stopCause: cause })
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
    // A wake from sleep or unlock means the machine slept with the mic open.
    const offResume = window.hermesDesktop?.onPowerResume?.(() => stopFor('sleep'))

    if (offResume) {
      offs.push(offResume)
    }
  }

  offs.push(
    $activeProfile.listen(profile => profile !== owner.profile && stopFor('owner-changed')),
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
    ok = await controller.start(readiness)
  } catch (error) {
    patchRecording({ snapshot: { ...controller.getSnapshot(), state: 'failed', error: String(error) } })
  }

  if (!ok) {
    patchRecording({ stopCause: 'failed' })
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

function meetSnapshotFromCapture(snapshot: LocalCaptureSnapshot): MeetRecorderSnapshot {
  const state: MeetRecorderState =
    snapshot.status === 'recording' || snapshot.status === 'paused' || snapshot.status === 'stopped'
      ? snapshot.status
      : snapshot.status === 'error'
        ? 'failed'
        : snapshot.status === 'stopping'
          ? 'recording'
          : 'starting'

  return {
    state,
    elapsedMs: snapshot.elapsedMs,
    bytes: snapshot.bytes,
    mimeType: snapshot.mimeType,
    playbackUrl: snapshot.status === 'stopped' ? snapshot.playbackUrl : null,
    error: snapshot.error,
    stopReason: snapshot.stopReason ? CAPTURE_STOP_CAUSE[snapshot.stopReason] : null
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
    start: async readiness => (await capture.start({ readiness, consent: true })).ok,
    pause: () => capture.pause(),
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
