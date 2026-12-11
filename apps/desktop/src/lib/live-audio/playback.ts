import { pcm16leToFloat } from './pcm'

// Gapless playback of streamed PCM16LE mono audio through one AudioContext.
//
// Rate-agnostic: every chunk carries its own sample rate and becomes its own
// `createBuffer(1, n, rate)`, so a model that switches 24 kHz -> 16 kHz mid-reply
// needs no flush; the context resamples each buffer and the schedule stays contiguous.
//
//   prime        first audio after idle starts `primeMs` (60, clamped 40..80) ahead of
//                currentTime so jittery arrival does not starve the first buffers.
//   underrun     the schedule ran dry (playheadEnd < currentTime): count it and re-prime
//                from currentTime. Nothing is ever scheduled in the past.
//   max ahead    no scheduled buffer ends further than `maxAheadMs` (2 s) beyond currentTime:
//                a chunk that would overshoot is split at a sample boundary and its exact
//                remainder waits at the head of the pending queue until time advances. Audio
//                is never dropped, so a flush stays cheap and the schedule stays short.
//   coalescing   chunks of equal rate that arrive back to back are merged into buffers of
//                at least 20 ms (at most 0.5 s) to avoid hundreds of tiny nodes.
//   generation   `enqueue` drops chunks tagged with an older generation; `flush()` bumps it,
//                so audio decoded before an interruption can never leak into the next turn.
//   isPlaying    live scheduled-source count, not a clock estimate, so an iOS context that
//                stalls mid-reply keeps reporting "playing"; a drain watchdog clears the
//                count if `onended` never fires for sources whose time has passed.

const DEFAULT_PRIME_MS = 60
const MIN_PRIME_MS = 40
const MAX_PRIME_MS = 80
const DEFAULT_MAX_AHEAD_MS = 2_000
const MIN_BUFFER_SEC = 0.02
const MAX_BUFFER_SEC = 0.5
const COALESCE_HOLD_MS = 20
const AHEAD_POLL_MIN_MS = 25
const DRAIN_GRACE_MS = 10_000
const BYTES_PER_SAMPLE = 2

export interface PcmStreamPlayerOptions {
  /** Lead before the first buffer after idle starts; clamped to 40..80 ms. */
  primeMs?: number
  /** Scheduled-ahead cap; audio beyond it is held and scheduled later, never dropped. */
  maxAheadMs?: number
  onPlayingChange?: (playing: boolean) => void
  /** Defaults to `context.destination`. */
  destination?: AudioNode
}

interface PendingChunk {
  pcm: Uint8Array
  rate: number
}

function seconds(bytes: number, rate: number): number {
  return bytes / BYTES_PER_SAMPLE / rate
}

export class PcmStreamPlayer {
  private readonly context: AudioContext
  private readonly destination: AudioNode
  private readonly primeSec: number
  private readonly maxAheadSec: number
  private readonly onPlayingChange: ((playing: boolean) => void) | undefined
  private readonly sources = new Set<AudioBufferSourceNode>()
  private pending: PendingChunk[] = []
  private playheadEnd = 0
  private audibleEndSec = 0
  private pumpTimer: null | ReturnType<typeof setTimeout> = null
  private drainTimer: null | ReturnType<typeof setTimeout> = null
  private announcedPlaying = false
  private disposed = false
  private generationCount = 0
  private underrunCount = 0

  constructor(context: AudioContext, options: PcmStreamPlayerOptions = {}) {
    this.context = context
    this.destination = options.destination ?? context.destination
    this.primeSec = Math.min(MAX_PRIME_MS, Math.max(MIN_PRIME_MS, options.primeMs ?? DEFAULT_PRIME_MS)) / 1000
    // Never below prime + one minimum buffer, or nothing could ever fit under the cap.
    this.maxAheadSec = Math.max((options.maxAheadMs ?? DEFAULT_MAX_AHEAD_MS) / 1000, this.primeSec + MIN_BUFFER_SEC)
    this.onPlayingChange = options.onPlayingChange
  }

  get generation(): number {
    return this.generationCount
  }

  get underruns(): number {
    return this.underrunCount
  }

  get isPlaying(): boolean {
    return this.sources.size > 0
  }

  /**
   * Context time the last scheduled sample ends; 0 until something plays and again after
   * `flush()`. It deliberately stays put once the sources drain, because the half-duplex
   * echo gate keeps the mic closed for a tail after this moment.
   */
  get scheduledEnd(): number {
    return this.playheadEnd
  }

  /**
   * Context time the last audible sample ends. Follows `scheduledEnd` while scheduling, but
   * `flush()` pins it to the moment the speaker actually went quiet instead of resetting it,
   * so the half-duplex echo gate still covers the ring-out after an Interrupt.
   */
  get audibleEnd(): number {
    return this.audibleEndSec
  }

  enqueue(pcm: Uint8Array, rate: number, generation: number): void {
    const bytes = pcm.byteLength - (pcm.byteLength % BYTES_PER_SAMPLE)

    if (this.disposed || generation !== this.generationCount || bytes === 0) {
      return
    }

    this.pending.push({ pcm: pcm.subarray(0, bytes), rate })
    this.pump(false)
  }

  /** Stops every source and returns the new generation to tag later `enqueue` calls with. */
  flush(): number {
    this.clearPumpTimer()
    this.clearDrainTimer()
    this.pending = []

    const now = this.context.currentTime

    // A flush with nothing scheduled since the last one (local Interrupt, then the server's
    // `interrupted`) must keep the earlier stop time, or the echo tail would be zeroed early.
    if (this.sources.size > 0) {
      this.audibleEndSec = now
    } else if (this.playheadEnd !== 0) {
      this.audibleEndSec = Math.min(this.playheadEnd, now)
    }

    for (const source of this.sources) {
      // Detach first: a stopped source still fires `onended`, which must not touch the new generation's count.
      source.onended = null
      source.stop()
    }

    this.sources.clear()
    this.playheadEnd = 0
    this.generationCount += 1
    this.syncPlaying()

    return this.generationCount
  }

  dispose(): void {
    this.flush()
    this.disposed = true
  }

  private pump(releaseShort: boolean): void {
    this.clearPumpTimer()

    while (this.pending.length > 0) {
      // One start timestamp feeds both the cap check and the schedule, so a re-prime after an
      // underrun can never push a fitted run past the cap.
      // The clock is read once per iteration: a getter that advances between reads must not
      // let the start and the cap disagree.
      const now = this.context.currentTime
      const start = this.projectedStart(now)
      const room = now + this.maxAheadSec - start

      if (room < MIN_BUFFER_SEC) {
        this.armPump(Math.max(AHEAD_POLL_MIN_MS, (MIN_BUFFER_SEC - room) * 1000), false)

        return
      }

      const taken = this.takeRun(releaseShort)

      if (!taken) {
        this.armPump(COALESCE_HOLD_MS, true)

        return
      }

      const run = this.fitRun(taken, room)

      this.schedule(run, start, now)
    }
  }

  // Merges the leading equal-rate chunks. A run that is still short and is all there is
  // waits briefly for its neighbours (null) unless the hold timer already expired.
  private takeRun(releaseShort: boolean): null | PendingChunk {
    const { rate } = this.pending[0]
    let count = 0
    let bytes = 0

    while (count < this.pending.length && this.pending[count].rate === rate && seconds(bytes, rate) < MAX_BUFFER_SEC) {
      bytes += this.pending[count].pcm.byteLength
      count += 1
    }

    if (!releaseShort && count === this.pending.length && seconds(bytes, rate) < MIN_BUFFER_SEC) {
      return null
    }

    const taken = this.pending.splice(0, count)

    if (taken.length === 1) {
      return taken[0]
    }

    const pcm = new Uint8Array(bytes)
    let offset = 0

    for (const chunk of taken) {
      pcm.set(chunk.pcm, offset)
      offset += chunk.pcm.byteLength
    }

    return { pcm, rate }
  }

  // Cuts the run at a sample boundary so its end stays inside `room`; the exact remainder goes
  // back to the head of the queue.
  private fitRun(run: PendingChunk, room: number): PendingChunk {
    const keepBytes = Math.floor(room * run.rate) * BYTES_PER_SAMPLE

    if (keepBytes >= run.pcm.byteLength) {
      return run
    }

    this.pending.unshift({ pcm: run.pcm.subarray(keepBytes), rate: run.rate })

    return { pcm: run.pcm.subarray(0, keepBytes), rate: run.rate }
  }

  private schedule(run: PendingChunk, startAt: number, now: number): void {
    const samples = pcm16leToFloat(run.pcm)
    const buffer = this.context.createBuffer(1, samples.length, run.rate)

    buffer.getChannelData(0).set(samples)

    const source = this.context.createBufferSource()

    source.buffer = buffer
    source.connect(this.destination)
    source.onended = () => this.handleEnded(source)

    if (this.playheadEnd !== 0 && this.playheadEnd < now) {
      this.underrunCount += 1
    }

    source.start(startAt)
    this.sources.add(source)
    this.playheadEnd = startAt + buffer.duration
    this.audibleEndSec = this.playheadEnd
    this.syncPlaying()
    this.armDrainWatchdog()
  }

  // Where the next buffer would start; pure, so the cap can be checked before committing.
  private projectedStart(now: number): number {
    return this.playheadEnd === 0 || this.playheadEnd < now ? now + this.primeSec : this.playheadEnd
  }

  // Set membership is the guard: a source dropped by flush() or the watchdog is no longer
  // in the set, so a late `onended` for it cannot decrement the live count.
  private handleEnded(source: AudioBufferSourceNode): void {
    if (this.sources.delete(source)) {
      // Nothing left to watch: a pending watchdog would only fire against an already drained player.
      if (this.sources.size === 0) {
        this.clearDrainTimer()
      }

      this.syncPlaying()
    }
  }

  private syncPlaying(): void {
    const playing = this.sources.size > 0

    if (playing !== this.announcedPlaying) {
      this.announcedPlaying = playing
      this.onPlayingChange?.(playing)
    }
  }

  private armPump(ms: number, releaseShort: boolean): void {
    this.pumpTimer = setTimeout(() => {
      this.pumpTimer = null
      this.pump(releaseShort)
    }, ms)
  }

  // Safari can lose `onended` (a context interrupted mid-source); without this the pill
  // would read "speaking" forever.
  private armDrainWatchdog(): void {
    this.clearDrainTimer()

    const remainingMs = Math.max(0, this.playheadEnd - this.context.currentTime) * 1000

    this.drainTimer = setTimeout(() => {
      this.drainTimer = null
      this.drainStuckSources()
    }, remainingMs + DRAIN_GRACE_MS)
  }

  private drainStuckSources(): void {
    // A suspended context freezes currentTime; real time passing is not proof the audio played.
    if (this.playheadEnd > this.context.currentTime) {
      this.armDrainWatchdog()

      return
    }

    for (const source of this.sources) {
      source.onended = null
    }

    this.sources.clear()
    this.syncPlaying()
  }

  private clearPumpTimer(): void {
    if (this.pumpTimer !== null) {
      clearTimeout(this.pumpTimer)
      this.pumpTimer = null
    }
  }

  private clearDrainTimer(): void {
    if (this.drainTimer !== null) {
      clearTimeout(this.drainTimer)
      this.drainTimer = null
    }
  }
}
