// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { MeetingAudioReadiness } from '@/app/meet/audio-readiness'
import type { HermesConnection } from '@/global'
import { hermesApi } from '@/hermes'

import type { PresenceSnapshot } from '../../electron/presence'

import {
  $meetInventory,
  $meetRecording,
  currentMeetOwner,
  discardMeetRecording,
  loadMeetInventory,
  localCaptureMeetRecorder,
  type MeetRecorderController,
  type MeetRecorderSnapshot,
  registerMeetRecorder,
  resumeMeetRecording,
  startMeetRecording,
  stopMeetRecording
} from './meet'
import { $activeGatewayProfile } from './profile'
import { $connection, $gatewayState } from './session'

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<Record<string, unknown>>()), hermesApi: vi.fn() }))

const readiness = { canStart: true } as MeetingAudioReadiness
const gateway = (baseUrl: string, mode: 'local' | 'remote' = 'local') =>
  ({ baseUrl, mode, token: 't', wsUrl: '', logs: [] }) as unknown as HermesConnection

function recorder() {
  const calls: string[] = []
  let snapshot: MeetRecorderSnapshot = { state: 'starting', elapsedMs: 0, bytes: 0, mimeType: null, playbackUrl: null, error: null, stopReason: null }
  const listeners = new Set<(s: MeetRecorderSnapshot) => void>()
  const emit = (state: MeetRecorderSnapshot['state']) => {
    snapshot = { ...snapshot, state }
    listeners.forEach(l => l(snapshot))
  }
  const controller: MeetRecorderController = {
    start: async () => (calls.push('start'), emit('recording'), true),
    pause: () => void (calls.push('pause'), emit('paused')),
    resume: () => void (calls.push('resume'), emit('recording')),
    stop: async () => void (calls.push('stop'), emit('stopped')),
    discard: () => void calls.push('discard'),
    getSnapshot: () => snapshot,
    subscribe: l => (listeners.add(l), () => void listeners.delete(l))
  }

  return { calls, controller }
}

let rig = recorder()

// The preload bridge: main's powerMonitor suspend/lock push and presence flags.
const power = (() => {
  const suspendListeners = new Set<() => void>()
  const presenceListeners = new Set<(s: PresenceSnapshot) => void>()
  let seq = 0

  return {
    suspend: () => suspendListeners.forEach(l => l()),
    presence: (flags: { locked: boolean; suspended: boolean }) =>
      presenceListeners.forEach(l =>
        l({ system: true, idleSeconds: 0, ...flags, seq: ++seq, sampledAt: Date.now() })
      ),
    bridge: {
      onPowerSuspend: (cb: () => void) => (suspendListeners.add(cb), () => void suspendListeners.delete(cb)),
      presence: {
        get: async () => ({ system: true, idleSeconds: 0, locked: false, suspended: false, seq, sampledAt: 0 }),
        onChange: (cb: (s: PresenceSnapshot) => void) => (presenceListeners.add(cb), () => void presenceListeners.delete(cb))
      }
    },
    listenerCount: () => suspendListeners.size + presenceListeners.size
  }
})()

beforeEach(() => {
  rig = recorder()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = power.bridge
  registerMeetRecorder(() => rig.controller)
  $activeGatewayProfile.set('work')
  $connection.set(gateway('http://127.0.0.1:9119'))
  $gatewayState.set('open')
})

afterEach(() => {
  discardMeetRecording()
  registerMeetRecorder(null)
  $connection.set(null)
  $gatewayState.set('idle')
  $activeGatewayProfile.set('default')
  expect(power.listenerCount()).toBe(0)
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  vi.unstubAllGlobals()
})

async function started() {
  expect(await startMeetRecording(currentMeetOwner(), readiness)).toBe(true)
  expect($meetRecording.get()?.snapshot.state).toBe('recording')
}

describe('meet recording lifecycle', () => {
  it.each([
    ['profile switch', () => $activeGatewayProfile.set('home'), 'owner-changed'],
    // Same profile name, different gateway: still a different owner.
    ['gateway switch, same profile', () => $connection.set(gateway('https://other.example', 'remote')), 'owner-changed'],
    ['disconnect', () => $connection.set(null), 'disconnected'],
    ['window hidden', () => {
      Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' })
      document.dispatchEvent(new Event('visibilitychange'))
      Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' })
    }, 'hidden'],
    ['sleep (page frozen)', () => document.dispatchEvent(new Event('freeze')), 'sleep']
  ] as const)('%s stops it, records why, and nothing resumes it', async (_label, edge, cause) => {
    await started()
    edge()
    await Promise.resolve()
    expect($meetRecording.get()).toMatchObject({ stopCause: cause, snapshot: { state: 'stopped' } })
    // Coming back never restarts or resumes the recorder.
    $activeGatewayProfile.set('work')
    $connection.set(gateway('http://127.0.0.1:9119'))
    document.dispatchEvent(new Event('visibilitychange'))
    resumeMeetRecording()
    expect(rig.calls).toEqual(['start', 'stop'])
  })

  it.each([
    ['socket closed', () => $gatewayState.set('closed'), 'disconnected'],
    ['socket error', () => $gatewayState.set('error'), 'disconnected'],
    ['OS suspend', () => power.suspend(), 'sleep'],
    ['screen locked (presence)', () => power.presence({ locked: true, suspended: false }), 'sleep'],
    ['machine suspended (presence)', () => power.presence({ locked: false, suspended: true }), 'sleep']
  ] as const)('%s stops it while the descriptor and page stay up', async (_label, edge, cause) => {
    await started()
    edge()
    await Promise.resolve()
    expect($meetRecording.get()).toMatchObject({ stopCause: cause, snapshot: { state: 'stopped' } })
    expect(rig.calls).toEqual(['start', 'stop'])
  })

  it('an idle presence push or a reconnecting socket leaves it recording', async () => {
    await started()
    power.presence({ locked: false, suspended: false })
    $gatewayState.set('connecting')
    $gatewayState.set('open')
    await Promise.resolve()
    expect($meetRecording.get()?.snapshot.state).toBe('recording')
  })

  it('Stop while the mic prompt is pending ends the attempt instead of showing Starting', async () => {
    let pendingGrant = false
    vi.stubGlobal('navigator', {
      mediaDevices: { getUserMedia: () => ((pendingGrant = true), new Promise<MediaStream>(() => undefined)) }
    })
    vi.stubGlobal('MediaRecorder', class {})
    registerMeetRecorder(localCaptureMeetRecorder)
    const ready = { mode: 'in-person', canStart: true, micOnlyConfirmed: true, mic: { state: 'heard' } }
    const starting = startMeetRecording(currentMeetOwner(), ready as unknown as MeetingAudioReadiness)

    await vi.waitFor(() => expect(pendingGrant).toBe(true))
    expect($meetRecording.get()?.snapshot.state).toBe('starting')
    await stopMeetRecording('user')
    await starting
    expect($meetRecording.get()).toMatchObject({ stopCause: 'user', snapshot: { state: 'stopped', playbackUrl: null } })
  })

  it('refuses without a wired recorder, for a drifted owner, or while one is held', async () => {
    registerMeetRecorder(null)
    expect(await startMeetRecording(currentMeetOwner(), readiness)).toBe(false)
    registerMeetRecorder(() => rig.controller)
    expect(await startMeetRecording({ profile: 'work', gateway: 'remote|elsewhere' }, readiness)).toBe(false)
    await started()
    expect(await startMeetRecording(currentMeetOwner(), readiness)).toBe(false)
    expect(rig.calls).toEqual(['start'])
  })
})

describe('meet route inventory', () => {
  const routes = (provider: string) => ({ ok: true, schema: 1, local_stt: { provider, private: true }, routes: [] })

  function deferredRequests() {
    const pending: { profile: string; resolve: (value: unknown) => void }[] = []
    vi.mocked(hermesApi).mockReset()
    vi.mocked(hermesApi).mockImplementation(
      request =>
        new Promise(resolve => pending.push({ profile: (request as { profile: string }).profile, resolve })) as never
    )

    return pending
  }

  it('a slow answer for an earlier profile never replaces the newer one', async () => {
    const pending = deferredRequests()
    const first = loadMeetInventory('work')
    $activeGatewayProfile.set('home')
    const second = loadMeetInventory('home')
    pending[1].resolve(routes('home-stt'))
    await second
    pending[0].resolve(routes('work-stt'))
    await first
    expect($meetInventory.get()?.localTranscription?.provider).toBe('home-stt')
  })

  it('a gateway switch drops the old answer and reloads for the new gateway', async () => {
    const pending = deferredRequests()
    const first = loadMeetInventory('work')
    $connection.set(gateway('https://other.example', 'remote'))
    expect(pending).toHaveLength(1)
    const second = loadMeetInventory('work')
    pending[0].resolve(routes('old-gateway'))
    await first
    expect($meetInventory.get()).toBeNull()
    pending[1].resolve(routes('new-gateway'))
    await second
    expect($meetInventory.get()?.localTranscription?.provider).toBe('new-gateway')
  })
})
