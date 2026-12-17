// Synthetic media for the readiness tests: no device is ever opened. A stream
// is a set of fake tracks; the AudioContext's analyser reports a fixed
// amplitude so "heard" vs "silent" is deterministic.

import { vi } from 'vitest'

import type { AudioReadinessMedia } from './audio-readiness'

export interface SyntheticTrack {
  kind: 'audio'
  readyState: 'live' | 'ended'
  stop: ReturnType<typeof vi.fn>
  addEventListener: (type: string, listener: () => void) => void
  /** Simulate the OS ending the track (unplug, sleep, another app). */
  end: () => void
}

export function syntheticStream(): { stream: MediaStream; track: SyntheticTrack } {
  const listeners: (() => void)[] = []

  const track: SyntheticTrack = {
    kind: 'audio',
    readyState: 'live',
    stop: vi.fn(() => {
      track.readyState = 'ended'
    }),
    addEventListener: (type, listener) => {
      if (type === 'ended') {
        listeners.push(listener)
      }
    },
    end: () => {
      track.readyState = 'ended'
      listeners.splice(0).forEach(listener => listener())
    }
  }

  const stream = { getTracks: () => [track], getAudioTracks: () => [track] } as unknown as MediaStream

  return { stream, track }
}

export function syntheticMedia(amplitude: number) {
  const contexts: { closed: boolean }[] = []
  let resolveGrant: ((stream: MediaStream) => void) | null = null
  let rejectGrant: ((error: unknown) => void) | null = null
  const { stream, track } = syntheticStream()

  const media: Required<AudioReadinessMedia> = {
    getUserMedia: vi.fn(
      () =>
        new Promise<MediaStream>((resolve, reject) => {
          resolveGrant = resolve
          rejectGrant = reject
        })
    ),
    createAudioContext: () => {
      const record = { closed: false }
      contexts.push(record)

      return {
        createAnalyser: () => ({
          fftSize: 1024,
          getFloatTimeDomainData: (frame: Float32Array) => frame.fill(amplitude)
        }),
        createMediaStreamSource: () => ({ connect: () => undefined })
      } as unknown as AudioContext
    },
    closeAudioContext: () => {
      contexts[contexts.length - 1]!.closed = true
    }
  }

  return {
    media,
    stream,
    track,
    contexts,
    grant: () => resolveGrant?.(stream),
    deny: (name: string) => rejectGrant?.(Object.assign(new Error(name), { name }))
  }
}
