// One capture graph for a whole Voice Chat: a single getUserMedia stream,
// AudioContext and level worklet stay open from start to End, and each
// listening take, the live-STT feed and the barge-in monitor subscribe to it.
// Re-opening the device per turn cost a permission round trip, a context
// close/open and a worklet load (100–500 ms of deafness right after a reply),
// and the barge monitor's second capture stream contended with the first.
//
// A ~1 s ring of PCM is kept at all times, so a stream opened at speech onset
// still hears the first syllable.
//
// Given an uncancelled capture of the same device, the graph also reads it for
// talk-over (voice-talk-over): the echo canceller holds the user's first second
// down while the reply plays, so the barge-in monitor learns from this reading,
// ~0.2 s in, that the user is talking over the voice.

import { closeMeterContext } from '@/lib/mic-meter-context'
import { startVoiceLevelMeter } from '@/lib/voice-level-meter'
import { followVoiceMicrophone } from '@/lib/voice-mic-follow'
import { type EchoFilter, openEchoFilter } from '@/lib/voice-reference-aec'
import { SOUND_LEVEL } from '@/lib/voice-silent-take'
import { cutMicFrames, type MicFrames, openUncancelled, type TalkFrame } from '@/lib/voice-talk-over'

type BrowserAudioContext = typeof AudioContext

export type MicLevelListener = (level: number, audioTimeMs: number, isCurrent: boolean) => void

export interface SharedMic {
  /** The open capture; another one after `onSwitch`. */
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
  /** One reading per ~100 ms frame of whether the user talks over the voice; never fires
   *  without an uncancelled capture. */
  onTalk: (listener: (talk: TalkFrame) => void) => () => void
  /** The system microphone changed and `stream` is the new one. Levels and PCM go on by themselves;
   *  a recorder on the old stream ends here. */
  onSwitch: (listener: () => void) => () => void
  /** The last ~PRE_ROLL_MS of PCM, oldest first. */
  preRoll: () => ArrayBuffer[]
  release: () => void
}

/** How the conversation's capture is opened (again, when the microphone changes). */
export const SHARED_MIC_AUDIO: MediaTrackConstraints = { echoCancellation: true, noiseSuppression: true }

export const PRE_ROLL_MS = 1_000
/** A microphone switch ends the running recording: it waits for this long a pause (a turn's own hold). */
const SWITCH_PAUSE_MS = 1_250
/** Talk-over frames are read at speech rate; nothing is sent anywhere. */
const TALK_FRAME_RATE = 16_000

export interface SharedMicTalkOver {
  /** The same device with echo cancellation off, or null when the browser cannot give one.
   *  Attached when it opens: the conversation never waits for it. */
  uncancelled: Promise<MediaStream | null>
  /** The reply is audible right now (the echo evidence is read only then). */
  voiceAudible: () => boolean
}

function toPcm16(input: Float32Array): ArrayBuffer {
  const pcm = new Int16Array(input.length)

  for (let i = 0; i < input.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, input[i]))
    pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
  }

  return pcm.buffer
}

function captureEnded(stream: MediaStream): boolean {
  const tracks = stream.getAudioTracks?.() ?? []

  return tracks.length > 0 && tracks.every(track => track.readyState === 'ended')
}

function trackEchoCancellation(stream: MediaStream): boolean {
  const track = stream.getAudioTracks?.()[0]

  return track?.getSettings?.().echoCancellation === true
}

/** Build the shared graph on an already-open capture stream. Resolves once
 *  the level worklet runs (or failed: `failed` says which); never rejects. */
export async function createSharedMic(opened: MediaStream, talkOver: SharedMicTalkOver): Promise<SharedMic> {
  let stream = opened
  const levelListeners = new Set<MicLevelListener>()
  const pcmListeners = new Set<(chunk: ArrayBuffer) => void>()
  const failureListeners = new Set<() => void>()
  const talkListeners = new Set<(talk: TalkFrame) => void>()
  const switchListeners = new Set<() => void>()
  const ring: ArrayBuffer[] = []
  let ringSamples = 0
  let failed = false
  let released = false
  let context: AudioContext | null = null
  let echo: EchoFilter | null = null
  let stopMeter: (() => void) | null = null
  let tap: ScriptProcessorNode | null = null
  let talkTap: MicFrames | null = null
  let twin: MediaStream | null = null
  let switchSource: (next: MediaStream) => void = () => undefined
  let unfollow = () => {}
  let soundAt = -Infinity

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
    unfollow()
    stopMeter?.()
    stopMeter = null
    tap?.disconnect()
    tap = null
    echo?.stop()
    echo = null
    talkTap?.close()
    talkTap = null
    levelListeners.clear()
    pcmListeners.clear()
    failureListeners.clear()
    talkListeners.clear()
    switchListeners.clear()
    closeMeterContext(context)
    context = null
    stream.getTracks().forEach(track => track.stop())
    twin?.getTracks().forEach(track => track.stop())
  }

  const audioWindow = window as Window & { webkitAudioContext?: BrowserAudioContext }
  const AudioContextCtor = window.AudioContext || audioWindow.webkitAudioContext
  let sampleRate = 0

  if (!AudioContextCtor) {
    failed = true
  } else {
    try {
      const audioContext = new AudioContextCtor()
      let source = audioContext.createMediaStreamSource(stream)
      context = audioContext
      sampleRate = audioContext.sampleRate
      // Levels and PCM both read behind the filter, which outlives the meter and the microphone.
      const filter = openEchoFilter(audioContext)
      echo = filter
      source.connect(filter.input)

      const meter = startVoiceLevelMeter(
        audioContext,
        filter.output,
        (level, audioTimeMs, isCurrent) => {
          if (level >= SOUND_LEVEL) {
            soundAt = performance.now()
          }

          levelListeners.forEach(listener => listener(level, audioTimeMs, isCurrent))
        },
        fail
      )

      stopMeter = meter.stop

      switchSource = next => {
        const nextSource = audioContext.createMediaStreamSource(next)
        source.disconnect()
        nextSource.connect(filter.input)
        source = nextSource
      }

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
        filter.output.connect(node)
        node.connect(audioContext.destination)
        tap = node
      }
    } catch {
      fail()
    }
  }

  // The twin opens (or fails) on its own time; one arriving after End is closed at once.
  const attachTwin = async (opening: Promise<MediaStream | null>) => {
    const beside = stream
    const uncancelled = await opening

    if (!uncancelled) {
      return
    }

    if (released || !context || !tap || stream !== beside) {
      uncancelled.getTracks().forEach(track => track.stop())

      return
    }

    twin = uncancelled
    const onFrame = (_frame: Float32Array, talk: TalkFrame) => talkListeners.forEach(listener => listener(talk))
    const io = { onFrame, voicePlaying: talkOver.voiceAudible }
    talkTap = cutMicFrames(context, TALK_FRAME_RATE, [beside, uncancelled], io, () => false)
  }

  void attachTwin(talkOver.uncancelled)

  const adopt = (next: MediaStream) => {
    switchSource(next)
    talkTap?.close()
    talkTap = null
    twin?.getTracks().forEach(track => track.stop())
    twin = null
    stream = next
    switchListeners.forEach(listener => listener())
    void attachTwin(openUncancelled(next))
  }

  if (!released) {
    const quiet = () => performance.now() - soundAt >= SWITCH_PAUSE_MS
    unfollow = followVoiceMicrophone({ adopt, audio: SHARED_MIC_AUDIO, quiet, stream })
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
    get stream() {
      return stream
    },
    sampleRate,
    get echoCancellation() {
      return trackEchoCancellation(stream)
    },
    // A capture the OS ended (device switch, another app took the mic) is as
    // dead as a failed meter: the next take must open a fresh stream.
    get failed() {
      return failed || captureEnded(stream)
    },
    audioTimeMs: () => (context?.currentTime ?? 0) * 1_000,
    onLevel: subscribe(levelListeners),
    onPcm: subscribe(pcmListeners),
    onFailure: subscribe(failureListeners),
    onTalk: subscribe(talkListeners),
    onSwitch: subscribe(switchListeners),
    preRoll: () => [...ring],
    release
  }
}
