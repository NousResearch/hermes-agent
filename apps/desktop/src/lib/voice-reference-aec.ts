// Far-end playback reference bus and AudioWorklet attachment for same-app
// Acoustic Echo Cancellation (AEC). Playback paths publish their exact digital
// AudioBuffer chunks here; the shared mic graph subtracts them in real time so
// open-speaker TTS playback never triggers false barge-in on Windows or macOS.

import { AEC_SAMPLE_RATE } from './voice-reference-aec-core'
import processorUrl from './voice-reference-aec-processor.ts?worker&url'

export type EchoReferenceEvent =
  | { type: 'refChunk'; samples: Float32Array; delaySamples: number; append: boolean }
  | { type: 'clearRef' }

type EchoReferenceListener = (event: EchoReferenceEvent) => void

const listeners = new Set<EchoReferenceListener>()
const CHUNK_SAMPLES = AEC_SAMPLE_RATE / 2 // 0.5 s slices keep postMessage lightweight
const MAX_CACHED_REFS = 32

interface InFlightReference {
  pcm16k: Float32Array
  startMs: number
  endMs: number
}

const inFlightRefs: InFlightReference[] = []

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now()
}

function pruneExpiredRefs(now: number): void {
  let write = 0

  for (let i = 0; i < inFlightRefs.length; i += 1) {
    if (inFlightRefs[i].endMs > now) {
      inFlightRefs[write] = inFlightRefs[i]
      write += 1
    }
  }

  inFlightRefs.length = write
}

function emitPcmToListener(listener: EchoReferenceListener, pcm16k: Float32Array, baseDelaySamples: number): void {
  for (let offset = 0; offset < pcm16k.length; offset += CHUNK_SAMPLES) {
    const slice = pcm16k.subarray(offset, Math.min(pcm16k.length, offset + CHUNK_SAMPLES))
    listener({
      type: 'refChunk',
      samples: slice,
      delaySamples: baseDelaySamples + offset,
      append: offset > 0
    })
  }
}

/** Downmix an AudioBuffer to mono and resample to the 16 kHz AEC reference rate. */
export function downmixAndResampleTo16k(buffer: AudioBuffer): Float32Array | null {
  const chCount = buffer.numberOfChannels ?? 0
  const srcLen = buffer.length ?? 0

  if (chCount <= 0 || srcLen <= 0 || typeof buffer.getChannelData !== 'function') {
    return null
  }

  const srcRate = buffer.sampleRate || 48_000
  const channels: Float32Array[] = []

  for (let c = 0; c < chCount; c += 1) {
    channels.push(buffer.getChannelData(c))
  }

  const outLen = Math.max(1, Math.round((srcLen * AEC_SAMPLE_RATE) / srcRate))
  const out = new Float32Array(outLen)
  const ratio = srcLen / outLen
  const invCh = 1 / chCount
  const maxIdx = srcLen - 1

  for (let i = 0; i < outLen; i += 1) {
    const pos = i * ratio
    const idx = Math.min(maxIdx, Math.floor(pos))
    const next = Math.min(maxIdx, idx + 1)
    const frac = pos - Math.floor(pos)
    let sum = 0

    for (let c = 0; c < chCount; c += 1) {
      const a = channels[c][idx]
      const b = channels[c][next]
      sum += a + (b - a) * frac
    }

    out[i] = sum * invCh
  }

  return out
}

/** Publish a scheduled playback AudioBuffer as far-end AEC reference audio. */
export function publishEchoReferenceBuffer(buffer: AudioBuffer | null | undefined, delaySec = 0): void {
  if (!buffer) {
    return
  }

  const pcm16k = downmixAndResampleTo16k(buffer)

  if (!pcm16k || pcm16k.length === 0) {
    return
  }

  const clampedDelaySec = Math.max(0, delaySec)
  const now = nowMs()
  pruneExpiredRefs(now)

  const startMs = now + clampedDelaySec * 1_000
  const durationMs = (pcm16k.length / AEC_SAMPLE_RATE) * 1_000
  inFlightRefs.push({ pcm16k, startMs, endMs: startMs + durationMs })

  if (inFlightRefs.length > MAX_CACHED_REFS) {
    inFlightRefs.splice(0, inFlightRefs.length - MAX_CACHED_REFS)
  }

  if (listeners.size === 0) {
    return
  }

  const baseDelay = Math.round(clampedDelaySec * AEC_SAMPLE_RATE)

  for (const listener of listeners) {
    emitPcmToListener(listener, pcm16k, baseDelay)
  }
}

/** Clear unread future far-end reference samples when playback stops or is silenced. */
export function clearEchoReference(): void {
  inFlightRefs.length = 0

  if (listeners.size === 0) {
    return
  }

  const event: EchoReferenceEvent = { type: 'clearRef' }

  for (const listener of listeners) {
    listener(event)
  }
}

export function subscribeEchoReference(listener: EchoReferenceListener): () => void {
  listeners.add(listener)

  // Replay unread tail of any in-flight playback scheduled before this worklet attached.
  const now = nowMs()
  pruneExpiredRefs(now)

  for (const entry of inFlightRefs) {
    const elapsedSec = (now - entry.startMs) / 1_000

    if (elapsedSec < 0) {
      emitPcmToListener(listener, entry.pcm16k, Math.round(-elapsedSec * AEC_SAMPLE_RATE))
    } else {
      const skip = Math.floor(elapsedSec * AEC_SAMPLE_RATE)

      if (skip < entry.pcm16k.length) {
        const remaining = skip > 0 ? entry.pcm16k.subarray(skip) : entry.pcm16k
        emitPcmToListener(listener, remaining, 0)
      }
    }
  }

  return () => {
    listeners.delete(listener)
  }
}

export interface AttachedReferenceAec {
  readonly output: AudioNode
  readonly active: boolean
  stop: () => void
}

/**
 * Insert the reference-driven PBFDAF AEC AudioWorklet between `source` and downstream
 * level/PCM consumers. Gracefully falls back to returning `source` directly when
 * AudioWorklet is unavailable (e.g., jsdom tests or unsupported environments).
 */
export async function attachVoiceReferenceAec(
  context: AudioContext,
  source: MediaStreamAudioSourceNode
): Promise<AttachedReferenceAec> {
  if (
    typeof AudioWorkletNode === 'undefined' ||
    !context.audioWorklet ||
    typeof context.audioWorklet.addModule !== 'function'
  ) {
    return { output: source, active: false, stop: () => undefined }
  }

  let node: AudioWorkletNode | null = null
  let unsubscribe: (() => void) | null = null

  try {
    await context.audioWorklet.addModule(processorUrl)

    if (context.state === 'closed') {
      return { output: source, active: false, stop: () => undefined }
    }

    node = new AudioWorkletNode(context, 'hermes-voice-reference-aec', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      channelCount: 1,
      channelCountMode: 'explicit',
      channelInterpretation: 'speakers'
    })

    source.connect(node)

    unsubscribe = subscribeEchoReference(event => {
      try {
        node?.port.postMessage(event)
      } catch {
        // port closed
      }
    })

    const stop = () => {
      unsubscribe?.()
      unsubscribe = null

      if (!node) {
        return
      }

      try {
        node.port.postMessage({ type: 'dispose' })
      } catch {
        // ignore
      }

      node.port.close()

      try {
        source.disconnect(node)
      } catch {
        // ignore
      }

      try {
        node.disconnect()
      } catch {
        // ignore
      }

      node = null
    }

    return { output: node, active: true, stop }
  } catch {
    unsubscribe?.()

    try {
      if (node) {
        source.disconnect(node)
        node.disconnect()
      }
    } catch {
      // ignore
    }

    return { output: source, active: false, stop: () => undefined }
  }
}
