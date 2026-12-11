// Starting live voice on iOS WebKit: autoplay and microphone permission are only honoured when
// the AudioContext, its resume() and getUserMedia() are all kicked off synchronously inside the
// user's tap. One await first and Safari leaves the context suspended or the prompt unanswered
// for good. primeLiveAudio does exactly those calls and hands the pending results to the
// transport, so nothing that needs a gesture is left for later.

import {
  type LiveAudioEnvironment,
  liveAudioEnvironment,
  liveAudioSupport,
  LiveAudioUnsupportedError
} from './secure-context'

export const LIVE_MIC_CONSTRAINTS: MediaStreamConstraints = {
  video: false,
  audio: {
    channelCount: { ideal: 1 },
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true
  }
}

interface AudioSessionLike {
  type: string
}

interface AudioSessionNavigator {
  audioSession?: AudioSessionLike
}

export interface PrimeLiveAudioOptions {
  env?: LiveAudioEnvironment
  /** Wake-word listening owns the microphone until this settles; opening a second capture before then would fail or steal it. */
  micReleased?: Promise<void> | null
  navigatorLike?: AudioSessionNavigator
}

export interface PrimedLiveAudio {
  readonly context: AudioContext
  /** Rejects with the getUserMedia DOMException (denied, no device), or an AbortError once cancelled. */
  readonly microphone: Promise<MediaStream>
  /** Take ownership; false when already taken or when the unlock was cancelled or released. */
  claim(): boolean
  /** Abandon an unclaimed unlock: stops the microphone, including one that resolves late. No-op once claimed. */
  cancel(): void
  /** End the session: stops every microphone track, and drops its lease; the audio session is restored and the shared context suspended only when the last lease goes. */
  release(): void
  /** The browser closed the context and the owner built a replacement: the lease follows it, so the final release suspends the context actually in use and never one a newer handle shares. */
  rebindContext(next: AudioContext): void
  /** A fresh getUserMedia after the track ended (iOS revokes it on interruption); the old tracks are stopped first. */
  reacquireMicrophone(): Promise<MediaStream>
}

// One context for the page: Safari caps live contexts, and a context unlocked by a gesture stays
// unlocked, so a later session reuses it instead of paying for another tap.
let shared: AudioContext | null = null

export function sharedLiveAudioContext(env: LiveAudioEnvironment = liveAudioEnvironment()): AudioContext {
  if (shared && shared.state !== 'closed') {
    return shared
  }

  if (!env.AudioContextCtor) {
    throw new LiveAudioUnsupportedError('no-audio-context')
  }

  shared = new env.AudioContextCtor({ latencyHint: 'interactive' })

  return shared
}

// Handles overlap (a new tap can start before the old session finishes tearing down), but the
// context and the audio session are page-level. Each handle holds a lease; only the last release
// may restore the session type, and the type restored is the one seen before the first lease, not
// whatever an earlier handle left behind. The context is suspended by whichever release is last
// on that context, so a lease is always tied to the context it covers.
const sessionLeases = new Map<AudioSessionLike, { count: number; original: string }>()
const contextLeases = new Map<AudioContext, number>()

function holdContext(context: AudioContext): void {
  contextLeases.set(context, (contextLeases.get(context) ?? 0) + 1)
}

// True when no other handle still holds this context.
function dropContext(context: AudioContext): boolean {
  const remaining = (contextLeases.get(context) ?? 0) - 1

  if (remaining > 0) {
    contextLeases.set(context, remaining)

    return false
  }

  contextLeases.delete(context)

  return true
}

// The audio session is a progressive enhancement: a getter or setter that throws must not fail the unlock or skip cleanup.
function readSessionType(audioSession: AudioSessionLike): string {
  try {
    return audioSession.type ?? 'auto'
  } catch {
    return 'auto'
  }
}

function writeSessionType(audioSession: AudioSessionLike, type: string): void {
  try {
    audioSession.type = type
  } catch {
    // Best effort.
  }
}

function takeLease(audioSession: AudioSessionLike | undefined): () => void {
  if (audioSession) {
    const entry = sessionLeases.get(audioSession) ?? { count: 0, original: readSessionType(audioSession) }

    entry.count += 1
    sessionLeases.set(audioSession, entry)
    // WebKit's default session can settle on playback-only once audio starts; 'play-and-record'
    // keeps capture and playback usable together.
    writeSessionType(audioSession, 'play-and-record')
  }

  let held = true

  return () => {
    if (!held) {
      return
    }

    held = false

    const entry = audioSession && sessionLeases.get(audioSession)

    if (audioSession && entry) {
      entry.count -= 1

      if (entry.count === 0) {
        // Forget the entry first so a throwing setter cannot strand it for the next session.
        sessionLeases.delete(audioSession)
        writeSessionType(audioSession, entry.original)
      }
    }
  }
}

function stopStream(stream: MediaStream): void {
  for (const track of stream.getTracks()) {
    track.stop()
  }
}

function abortError(): DOMException {
  return new DOMException('The microphone request was cancelled.', 'AbortError')
}

export function primeLiveAudio(options: PrimeLiveAudioOptions = {}): PrimedLiveAudio {
  const env = options.env ?? liveAudioEnvironment()
  const support = liveAudioSupport(env)

  if (!support.ok) {
    throw new LiveAudioUnsupportedError(support.reason)
  }

  const mediaDevices = env.mediaDevices as NonNullable<LiveAudioEnvironment['mediaDevices']>
  const context = sharedLiveAudioContext(env)

  const session =
    options.navigatorLike ?? (typeof navigator === 'undefined' ? undefined : (navigator as AudioSessionNavigator))

  const audioSession = session?.audioSession
  // The session type is set before resume() (with no await between) so the context starts under
  // play-and-record rather than a playback-only session.
  const releaseLease = takeLease(audioSession)
  let leased = context

  // Not awaited: the call itself is what Safari ties to the gesture. A rejection is deliberately
  // dropped (the lease stays held) because the transport re-checks context.state and surfaces "tap to resume".
  void context.resume().catch(() => undefined)

  holdContext(leased)

  const streams = new Set<MediaStream>()
  let claimed = false
  let finished = false
  let released = false

  const stopAll = () => {
    for (const stream of streams) {
      stopStream(stream)
    }

    streams.clear()
  }

  // async only so a synchronous getUserMedia throw becomes a rejection; the call still runs in this tick.
  const requestMicrophone = async (): Promise<MediaStream> => {
    const stream = await mediaDevices.getUserMedia(LIVE_MIC_CONSTRAINTS)

    if (finished) {
      // The permission prompt was answered after the session was abandoned; never leave the mic live.
      stopStream(stream)
      throw abortError()
    }

    streams.add(stream)

    return stream
  }

  const microphone = options.micReleased
    ? options.micReleased.then(() => {
        if (finished) {
          throw abortError()
        }

        return requestMicrophone()
      })
    : requestMicrophone()

  // Callers that never claim must not trip unhandledrejection; claimers still observe the rejection.
  void microphone.catch(() => undefined)

  return {
    context,
    microphone,
    claim() {
      if (claimed || finished) {
        return false
      }

      claimed = true

      return true
    },
    cancel() {
      if (claimed || finished) {
        return
      }

      finished = true
      // A later release() must not drop the same context lease again and suspend a newer holder.
      released = true
      stopAll()
      releaseLease()
      dropContext(leased)
    },
    rebindContext(next) {
      if (finished || next === leased) {
        return
      }

      dropContext(leased)
      leased = next
      holdContext(next)
    },
    release() {
      if (released) {
        return
      }

      released = true
      finished = true
      stopAll()

      releaseLease()

      if (dropContext(leased) && leased.state !== 'closed') {
        // Best effort: a context that refuses to suspend only keeps the audio session warm.
        void leased.suspend().catch(() => undefined)
      }
    },
    reacquireMicrophone() {
      if (finished) {
        return Promise.reject(abortError())
      }

      stopAll()

      return requestMicrophone()
    }
  }
}
