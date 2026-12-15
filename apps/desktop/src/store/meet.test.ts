// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { MeetingAudioReadiness } from '@/app/meet/audio-readiness'
import type { HermesConnection } from '@/global'

import {
  $meetRecording,
  currentMeetOwner,
  discardMeetRecording,
  type MeetRecorderController,
  type MeetRecorderSnapshot,
  registerMeetRecorder,
  resumeMeetRecording,
  startMeetRecording
} from './meet'
import { $activeProfile } from './profile'
import { $connection } from './session'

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

beforeEach(() => {
  rig = recorder()
  registerMeetRecorder(() => rig.controller)
  $activeProfile.set('work')
  $connection.set(gateway('http://127.0.0.1:9119'))
})

afterEach(() => {
  discardMeetRecording()
  registerMeetRecorder(null)
  $connection.set(null)
  $activeProfile.set('default')
})

async function started() {
  expect(await startMeetRecording(currentMeetOwner(), readiness)).toBe(true)
  expect($meetRecording.get()?.snapshot.state).toBe('recording')
}

describe('meet recording lifecycle', () => {
  it.each([
    ['profile switch', () => $activeProfile.set('home'), 'owner-changed'],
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
    $activeProfile.set('work')
    $connection.set(gateway('http://127.0.0.1:9119'))
    document.dispatchEvent(new Event('visibilitychange'))
    resumeMeetRecording()
    expect(rig.calls).toEqual(['start', 'stop'])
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
