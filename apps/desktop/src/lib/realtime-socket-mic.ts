import { $liveNoiseSuppression } from '@/store/voice-prefs'

import { openVoiceMicrophone } from './voice-input-device'
import { cutMicFrames, openUncancelled } from './voice-talk-over'

/**
 * The microphone of the Realtime socket engines (Grok Voice, ElevenLabs), cut into ~100 ms frames.
 * The call sends the uncancelled capture whenever `EchoRoute` (voice-talk-over) finds no echo path,
 * so a barge-in reaches the server from its first word.
 */

export interface RealtimeMic {
  /** The echo-cancelled capture (what the user hears themselves say), for level meters. */
  readonly stream: MediaStream
  setMuted(muted: boolean): void
  close(): void
}

const CANCELLED: MediaTrackConstraints = { autoGainControl: true, echoCancellation: true, noiseSuppression: true }

export interface RealtimeMicIO {
  /** One ~100 ms frame to send. */
  onFrame: (frame: Float32Array) => void
  /** Whether the voice's audio is playing right now (the echo evidence is read only then). */
  voicePlaying: () => boolean
  /** The user is talking over the voice, read off the uncancelled track (so only with no echo
   *  path): ~0.2 s after they start, where the server's VAD takes ~0.9 s while the voice plays. */
  onTalkOver: () => void
}

/** Open the mic at `rate` Hz, cut into ~100 ms frames. */
export async function openRealtimeMic(rate: number, io: RealtimeMicIO): Promise<RealtimeMic> {
  // `voice.live_noise_suppression` (default on): false drops the browser suppressor, which on iOS
  // travels with the voice-processing unit that some sessions band-limit (#179954).
  const cancelled = await openVoiceMicrophone({ ...CANCELLED, noiseSuppression: $liveNoiseSuppression.get() })
  const streams = [cancelled]
  let context: AudioContext | null = null
  let node: ScriptProcessorNode | null = null
  let muted = false

  const mic: RealtimeMic = {
    stream: cancelled,
    close: () => {
      if (node) {
        node.onaudioprocess = null
        node.disconnect()
      }

      void context?.close().catch(() => undefined)
      streams.forEach(stream => stream.getTracks().forEach(track => track.stop()))
    },
    setMuted: next => {
      muted = next

      for (const stream of streams) {
        for (const track of stream.getAudioTracks()) {
          track.enabled = !next
        }
      }
    }
  }

  if (typeof AudioContext === 'undefined') {
    return mic
  }

  const uncancelled = await openUncancelled()

  if (uncancelled) {
    streams.push(uncancelled)
  }

  try {
    context = new AudioContext({ sampleRate: rate })
    node = cutMicFrames(
      context,
      rate,
      streams,
      {
        onFrame: (frame, talk) => {
          if (talk.talkOver) {
            io.onTalkOver()
          }

          io.onFrame(frame)
        },
        voicePlaying: io.voicePlaying
      },
      () => muted
    )
  } catch (error) {
    // `mic` never reaches the caller (a device gone mid-setup, an unsupported rate): release it here.
    mic.close()

    throw error
  }

  return mic
}
