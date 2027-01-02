import { openVoiceMicrophone } from './voice-input-device'
import { followVoiceMicrophone } from './voice-mic-follow'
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
const stopCapture = (stream: MediaStream) => stream.getTracks().forEach(track => track.stop())

export interface RealtimeMicIO {
  /** One ~100 ms frame to send. */
  onFrame: (frame: Float32Array) => void
  /** Whether the voice's audio is playing right now (the echo evidence is read only then). */
  voicePlaying: () => boolean
  /** The user is talking over the voice, read off the uncancelled track (so only with no echo
   *  path): ~0.2 s after they start, where the server's VAD takes ~0.9 s while the voice plays. */
  onTalkOver: () => void
  /** The call moved to another microphone: this is its echo-cancelled capture. */
  onSwitch?: (stream: MediaStream) => void
}

/** Open the mic at `rate` Hz, cut into ~100 ms frames. It follows the system default microphone. */
export async function openRealtimeMic(rate: number, io: RealtimeMicIO): Promise<RealtimeMic> {
  let cancelled = await openVoiceMicrophone(CANCELLED)
  let uncancelled: MediaStream | null = null
  let context: AudioContext | null = null
  let node: null | ScriptProcessorNode = null
  let muted = false
  let closed = false
  let unfollow = () => {}

  const captures = () => (uncancelled ? [cancelled, uncancelled] : [cancelled])

  const applyMute = () =>
    captures().forEach(stream => stream.getAudioTracks().forEach(track => (track.enabled = !muted)))

  const cutFrames = (streams = captures()) => {
    const previous = node

    if (context && !closed) {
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
    }

    if (previous) {
      previous.onaudioprocess = null
      previous.disconnect()
    }
  }

  const mic: RealtimeMic = {
    get stream() {
      return cancelled
    },
    close: () => {
      closed = true
      unfollow()

      if (node) {
        node.onaudioprocess = null
        node.disconnect()
      }

      void context?.close().catch(() => undefined)
      captures().forEach(stopCapture)
    },
    setMuted: next => {
      muted = next
      applyMute()
    }
  }

  // The cancelled capture speaks at once; its uncancelled twin joins when it opens.
  const adopt = (next: MediaStream) => {
    cutFrames([next])

    if (uncancelled) {
      stopCapture(uncancelled)
      uncancelled = null
    }

    cancelled = next
    io.onSwitch?.(next)
    void openUncancelled(next).then(twin => {
      if (!twin) {
        return
      }

      if (closed || cancelled !== next) {
        stopCapture(twin)

        return
      }

      uncancelled = twin
      applyMute()
      cutFrames()
    })
  }

  if (typeof AudioContext === 'undefined') {
    return mic
  }

  uncancelled = await openUncancelled()

  try {
    context = new AudioContext({ sampleRate: rate })
    cutFrames()
  } catch (error) {
    // `mic` never reaches the caller (a device gone mid-setup, an unsupported rate): release it here.
    mic.close()

    throw error
  }

  unfollow = followVoiceMicrophone({ adopt, audio: CANCELLED, stream: cancelled })

  return mic
}
