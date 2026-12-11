import { Pcm16ByteAligner, type PcmStreamPlayer } from '@/lib/live-audio'

import type { GeminiTurnState } from './turn-state'

/** Keeps "speaking" up across the gap between two sentences so the pill does not flicker. */
const SPEAKING_TAIL_MS = 150

export interface ReplyOutputHost {
  /** The current player; it is replaced when the browser closes the audio context. */
  player(): PcmStreamPlayer | null
  /** A new audio segment also starts a new transcript line. */
  endTranscriptSegment(): void
  noteModelOutput(): void
  onSpeakingChange(speaking: boolean): void
}

/**
 * The model's reply on its way to the speaker: byte alignment of the PCM stream (one odd trailing byte is
 * carried within a segment and dropped at every boundary), the player hand-off, and the pill's "speaking"
 * state. The tail is armed on the active-to-inactive edge, not while active, so a gap between sentences
 * keeps the pill up for exactly one tail.
 */
export class ReplyOutput {
  private readonly aligner = new Pcm16ByteAligner()
  private rate = 0
  private tailUntil = 0
  private speaking = false
  private wasActive = false

  constructor(
    private readonly host: ReplyOutputHost,
    private readonly turn: GeminiTurnState,
    private readonly now: () => number
  ) {}

  get playing(): boolean {
    return this.host.player()?.isPlaying ?? false
  }

  /** Plays one decoded chunk. The caller has already dropped chunks from before a pause or Interrupt. */
  play(data: Uint8Array, rate: number): void {
    const player = this.host.player()

    if (!player || !this.turn.onAudio()) {
      return
    }

    this.host.noteModelOutput()

    if (rate !== this.rate) {
      this.aligner.reset()
      this.rate = rate
    }

    const bytes = this.aligner.push(data)

    if (bytes.length > 0) {
      // Read at the synchronous call, after the caller validated the frame's ingress epoch.
      player.enqueue(bytes, rate, player.generation)
    }

    this.refresh()
  }

  /** Audio segment boundary (turn complete, paused reply, new setup). */
  endSegment(): void {
    this.aligner.reset()
    this.rate = 0
  }

  /** Stops local playback and starts a new audio segment. The server keeps its own turn state. */
  silence(): void {
    this.host.player()?.flush()
    this.endSegment()
    this.host.endTranscriptSegment()
    this.refresh()
  }

  refresh(): void {
    const now = this.now()
    const active = (this.turn.modelTurnActive && !this.turn.suppressing) || this.playing

    if (this.wasActive && !active) {
      this.tailUntil = now + SPEAKING_TAIL_MS
    }

    this.wasActive = active
    this.setSpeaking(active || now < this.tailUntil)
  }

  /** Session end: the pill must not stay lit. */
  stop(): void {
    this.setSpeaking(false)
  }

  private setSpeaking(speaking: boolean): void {
    if (speaking !== this.speaking) {
      this.speaking = speaking
      this.host.onSpeakingChange(speaking)
    }
  }
}
