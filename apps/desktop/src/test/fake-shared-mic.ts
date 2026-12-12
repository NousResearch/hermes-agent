import { vi } from 'vitest'

import type { MicLevelListener, SharedMic } from '@/lib/voice-shared-mic'

/** A SharedMic test double whose level/PCM feeds tests drive by hand. */
export function fakeSharedMic(overrides: Partial<SharedMic> = {}) {
  const levels = new Set<MicLevelListener>()
  const pcm = new Set<(chunk: ArrayBuffer) => void>()
  const failures = new Set<() => void>()

  const mic = {
    stream: { getTracks: () => [] } as unknown as MediaStream,
    sampleRate: 48_000,
    echoCancellation: true,
    failed: false,
    audioTimeMs: () => 0,
    onLevel: (listener: MicLevelListener) => (levels.add(listener), () => void levels.delete(listener)),
    onPcm: (listener: (chunk: ArrayBuffer) => void) => (pcm.add(listener), () => void pcm.delete(listener)),
    onFailure: (listener: () => void) => (failures.add(listener), () => void failures.delete(listener)),
    preRoll: () => [] as ArrayBuffer[],
    release: vi.fn(),
    ...overrides
  } satisfies SharedMic

  return {
    mic,
    emitPcm: (chunk: ArrayBuffer) => pcm.forEach(listener => listener(chunk)),
    emitLevel: (level: number, audioTimeMs: number) => levels.forEach(listener => listener(level, audioTimeMs, true)),
    pcmListeners: () => pcm.size
  }
}

/** Drop-in for `openSharedMic` in hook tests that mock the recorder module. */
export async function openFakeSharedMic(): Promise<SharedMic> {
  return fakeSharedMic().mic
}
