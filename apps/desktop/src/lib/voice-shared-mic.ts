// One capture graph for a whole Voice Chat: a single getUserMedia stream,
// AudioContext and level worklet stay open from start to End, and each
// listening take, the live-STT feed and the barge-in monitor subscribe to it.
// Re-opening the device per turn cost a permission round trip, a context
// close/open and a worklet load (100–500 ms of deafness right after a reply),
// and the barge monitor's second capture stream contended with the first.
//
// A ~1 s ring of PCM is kept at all times, so a stream opened at speech onset
// still hears the first syllable.

import { closeMeterContext } from '@/lib/mic-meter-context'
import { startVoiceLevelMeter } from '@/lib/voice-level-meter'

type BrowserAudioContext = typeof AudioContext

export type MicLevelListener = (level: number, audioTimeMs: number, isCurrent: boolean) => void

export interface SharedMic {
  readonly stream: MediaStream
  /** PCM rate of `onPcm` chunks (the context's rate); 0 when there is no context. */
  readonly sampleRate: number
  /** The browser applied echo cancellation to the capture track. */
  readonly echoCancellation: boolean
  /** The level meter died (or never started); listeners hear nothing more. */
  readonly failed: boolean
  /** The context's audio clock (ms), the time base level callbacks report. */
  audioTimeMs: () => number
  onLevel: (listener: MicLevelListener) => () => void
  onPcm: (listener: (chunk: ArrayBuffer) => void) => () => void
  onFailure: (listener: () => void) => () => void
  /** The last ~PRE_ROLL_MS of PCM, oldest first. */
  preRoll: () => ArrayBuffer[]
  release: () => void
}

const PRE_ROLL_MS = 1_000

function toPcm16(input: Float32Array): ArrayBuffer {
  const pcm = new Int16Array(input.length)

  for (let i = 0; i < input.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, input[i]))
    pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
  }

  return pcm.buffer
}

function trackEchoCancellation(stream: MediaStream): boolean {
  const track = stream.getAudioTracks?.()[0]

  return track?.getSettings?.().echoCancellation === true
}

/** Build the shared graph on an already-open capture stream. Resolves once
 *  the level worklet runs (or failed: `failed` says which); never rejects. */
export async function createSharedMic(stream: MediaStream): Promise<SharedMic> {
  const levelListeners = new Set<MicLevelListener>()
  const pcmListeners = new Set<(chunk: ArrayBuffer) => void>()
  const failureListeners = new Set<() => void>()
  const ring: ArrayBuffer[] = []
  let ringSamples = 0
  let failed = false
  let released = false
  let context: AudioContext | null = null
  let stopMeter: (() => void) | null = null
  let tap: ScriptProcessorNode | null = null

  const fail = () => {
    if (failed || released) {
      return
    }

    failed = true
    stopMeter?.()
    stopMeter = null
    failureListeners.forEach(listener => listener())
  }

  const release = () => {
    if (released) {
      return
    }

    released = true
    stopMeter?.()
    stopMeter = null
    tap?.disconnect()
    tap = null
    levelListeners.clear()
    pcmListeners.clear()
    failureListeners.clear()
    closeMeterContext(context)
    context = null
    stream.getTracks().forEach(track => track.stop())
  }

  const audioWindow = window as Window & { webkitAudioContext?: BrowserAudioContext }
  const AudioContextCtor = window.AudioContext || audioWindow.webkitAudioContext
  let sampleRate = 0

  if (!AudioContextCtor) {
    failed = true
  } else {
    try {
      const audioContext = new AudioContextCtor()
      const source = audioContext.createMediaStreamSource(stream)
      context = audioContext
      sampleRate = audioContext.sampleRate

      const meter = startVoiceLevelMeter(
        audioContext,
        source,
        (level, audioTimeMs, isCurrent) => levelListeners.forEach(listener => listener(level, audioTimeMs, isCurrent)),
        fail
      )

      stopMeter = meter.stop

      if (!(await meter.ready)) {
        fail()
      }

      // PCM runs even when the worklet failed: live STT does not need levels.
      if (!released) {
        const node = audioContext.createScriptProcessor(4096, 1, 1)
        const maxSamples = (sampleRate * PRE_ROLL_MS) / 1_000

        node.onaudioprocess = event => {
          const chunk = toPcm16(event.inputBuffer.getChannelData(0))
          ring.push(chunk)
          ringSamples += chunk.byteLength / 2

          while (ring.length > 1 && ringSamples - ring[0].byteLength / 2 >= maxSamples) {
            ringSamples -= ring[0].byteLength / 2
            ring.shift()
          }

          pcmListeners.forEach(listener => listener(chunk))
        }

        // A tap only fires while connected through to the destination; output stays silent.
        source.connect(node)
        node.connect(audioContext.destination)
        tap = node
      }
    } catch {
      fail()
    }
  }

  const subscribe =
    <T>(set: Set<T>) =>
    (listener: T) => {
      if (!released) {
        set.add(listener)
      }

      return () => void set.delete(listener)
    }

  return {
    stream,
    sampleRate,
    echoCancellation: trackEchoCancellation(stream),
    get failed() {
      return failed
    },
    audioTimeMs: () => (context?.currentTime ?? 0) * 1_000,
    onLevel: subscribe(levelListeners),
    onPcm: subscribe(pcmListeners),
    onFailure: subscribe(failureListeners),
    preRoll: () => [...ring],
    release
  }
}
