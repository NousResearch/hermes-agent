import {
  type LiveAudioLifecycle,
  liveAudioSupport,
  LiveAudioUnsupportedError,
  type PcmCapture,
  PcmStreamPlayer,
  type PrimedLiveAudio,
  primeLiveAudio,
  sharedLiveAudioContext,
  startPcmCapture,
  watchLiveAudioLifecycle
} from '@/lib/live-audio'

/** Normalised RMS (0..1 of full scale) above which a mic frame counts as the user speaking. Room noise and
 *  echo-cancelled residue sit well under it; quiet speech sits well over it. */
export const SPEECH_RMS_THRESHOLD = 0.015

/** RMS of one PCM16LE mic frame as a fraction of full scale. */
export function pcm16Rms(frame: ArrayBuffer): number {
  const view = new DataView(frame)
  const samples = Math.floor(view.byteLength / 2)

  if (samples === 0) {
    return 0
  }

  let sum = 0

  for (let i = 0; i < samples; i += 1) {
    const value = view.getInt16(i * 2, true) / 32768

    sum += value * value
  }

  return Math.sqrt(sum / samples)
}

export interface SessionAudioHost {
  muted(): boolean
  socketOpen(): boolean
  onFrame(frame: ArrayBuffer): void
  onPlayingChange(): void
  onPause(): void
  onResumed(): void
  onNeedsResume(needed: boolean): void
  onReconnect(): void
  /** The browser closed the audio context and it could not be replaced; the session cannot continue. */
  onLost(): void
}

/**
 * The audio graph of one Gemini Live session: the primed unlock lease, the context, the reply player, the
 * microphone and its capture, and the lifecycle watcher that supervises them. Owning them together is what
 * lets a closed `AudioContext` be replaced as a unit (new context, player, capture and watcher) and what
 * guarantees the unlock lease is released exactly once. The session reads `player` and `context` through
 * this object every time, never caching them, because a rebuild swaps them.
 */
export class SessionAudio {
  context: AudioContext | null = null
  player: PcmStreamPlayer | null = null
  private primed: PrimedLiveAudio | null = null
  private microphone: MediaStream | null = null
  private capture: PcmCapture | null = null
  private lifecycle: LiveAudioLifecycle | null = null
  private disposed = false

  constructor(private readonly host: SessionAudioHost) {}

  /** Takes the audio primed inside the tap (or primes it). Throws without holding a lease on any failure. */
  claim(provided: null | PrimedLiveAudio | undefined): void {
    const support = liveAudioSupport()

    if (!support.ok) {
      provided?.cancel()

      throw new LiveAudioUnsupportedError(support.reason)
    }

    const primed = provided ?? primeLiveAudio()

    if (!primed.claim()) {
      throw new Error('The microphone for this voice session was already released')
    }

    this.primed = primed
    this.context = primed.context
    this.player = this.createPlayer(primed.context)
  }

  /** Starts the microphone and the watcher, then runs the first lifecycle check so a context that is already
   *  suspended, or a track already muted or ended, pauses instead of silently listening. */
  async startCapture(): Promise<void> {
    const primed = this.primed
    const context = this.context

    if (!primed || !context) {
      return
    }

    const stream = await primed.microphone

    if (this.disposed) {
      return
    }

    this.adopt(stream)

    const capture = await startPcmCapture(context, stream, frame => this.host.onFrame(frame))

    if (this.disposed) {
      capture.stop()

      return
    }

    this.capture = capture
    this.watch(context)
  }

  setMuted(muted: boolean): void {
    for (const track of this.microphone?.getAudioTracks() ?? []) {
      track.enabled = !muted
    }
  }

  /** Tap-to-resume. `resumeFromGesture` calls `context.resume()` before its first await, inside the tap. */
  resumeFromGesture(): Promise<boolean> {
    return this.lifecycle?.resumeFromGesture() ?? Promise.resolve(false)
  }

  /** Idempotent: stops capture, the watcher and the player, and drops the unlock lease once. */
  dispose(): void {
    if (this.disposed) {
      return
    }

    this.disposed = true
    this.capture?.stop()
    this.lifecycle?.dispose()
    this.player?.dispose()
    // The lease follows a replacement context (see replaceContext), so the last owner suspends the right one.
    this.primed?.release()
  }

  private createPlayer(context: AudioContext): PcmStreamPlayer {
    return new PcmStreamPlayer(context, { onPlayingChange: () => this.host.onPlayingChange() })
  }

  private adopt(stream: MediaStream): MediaStream {
    this.microphone = stream

    for (const track of stream.getAudioTracks()) {
      track.enabled = !this.host.muted()
    }

    return stream
  }

  private watch(context: AudioContext, initial?: ReturnType<LiveAudioLifecycle['state']>): void {
    const lifecycle = watchLiveAudioLifecycle({
      context,
      initial,
      onContextClosed: () => this.replaceContext(),
      onNeedsResume: needed => this.host.onNeedsResume(needed),
      onPause: () => this.host.onPause(),
      onRebuildCapture: () => this.rebuildCapture(context),
      onReconnect: () => this.host.onReconnect(),
      onResumed: () => this.host.onResumed(),
      socketOpen: () => this.host.socketOpen(),
      tracks: () => this.microphone?.getAudioTracks() ?? []
    })

    this.lifecycle = lifecycle
    void lifecycle.check().catch(() => this.host.onLost())
  }

  /** True when the microphone and capture are live again. A failure keeps the session paused on a tap. */
  private async rebuildCapture(context: AudioContext): Promise<boolean> {
    const primed = this.primed

    if (!primed || this.disposed) {
      return false
    }

    this.capture?.stop()
    this.capture = null

    try {
      const stream = this.adopt(await primed.reacquireMicrophone())

      const capture = await startPcmCapture(context, stream, frame => this.host.onFrame(frame))

      if (this.disposed) {
        capture.stop()

        return false
      }

      this.capture = capture

      return true
    } catch {
      return false
    }
  }

  /** The browser closed the context: build a new context, player, capture and watcher, and drop the old ones.
   *  The new context starts suspended outside a gesture, so the first check asks for a tap. */
  private async replaceContext(): Promise<void> {
    const primed = this.primed

    if (!primed || this.disposed) {
      return
    }

    // The session is already paused behind the closed context; the replacement watcher inherits that so
    // its first healthy check settles it instead of leaving the session stuck.
    const inherited = this.lifecycle?.state()

    this.capture?.stop()
    this.capture = null
    this.lifecycle?.dispose()
    this.lifecycle = null
    this.player?.dispose()
    this.player = null

    try {
      const context = sharedLiveAudioContext()

      primed.rebindContext(context)
      this.context = context
      this.player = this.createPlayer(context)
      const stream = this.adopt(await primed.reacquireMicrophone())
      const capture = await startPcmCapture(context, stream, frame => this.host.onFrame(frame))

      if (this.disposed) {
        capture.stop()

        return
      }

      this.capture = capture
      this.watch(context, inherited)
    } catch {
      this.host.onLost()
    }
  }
}
