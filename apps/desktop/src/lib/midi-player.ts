/** Web Audio MIDI playback with lookahead scheduling and independent track gain. */

import { firstNoteIndexAfter, maxNoteDuration, type ParsedMidiFile, soundingEnd } from './midi-parser'
import { MidiSynth } from './midi-synth'

const LOOKAHEAD_SEC = 0.14
const SCHEDULER_INTERVAL_MS = 30
const MASTER_VOLUME = 0.78

export class MidiWebAudioPlayer {
  private ctx: AudioContext | null = null
  private masterGain: GainNode | null = null
  private synth: MidiSynth | null = null
  private trackGains = new Map<number, GainNode>()

  private readonly midi: ParsedMidiFile
  private readonly maxNoteDur: number
  private timer: number | null = null
  private playing = false
  private disposed = false
  private playToken = 0
  private offsetSec = 0
  private startCtxTime = 0
  private nextNoteIndex = 0
  private muted = false
  private mutedTracks = new Set<number>()
  private readonly onEnded?: () => void

  constructor(midi: ParsedMidiFile, options?: { onEnded?: () => void }) {
    this.midi = midi
    this.maxNoteDur = maxNoteDuration(midi.notes, soundingEnd)
    this.onEnded = options?.onEnded
  }

  get isDisposed(): boolean {
    return this.disposed
  }

  get isPlaying(): boolean {
    return this.playing
  }

  getCurrentTime(): number {
    if (!this.playing || !this.ctx) {
      return this.offsetSec
    }

    return Math.min(this.midi.durationSec, Math.max(0, this.ctx.currentTime - this.startCtxTime))
  }

  setMuted(muted: boolean): void {
    this.muted = muted
    this.applyMasterGain()
  }

  setTrackFilters(mutedTracks: Set<number>, soloTrack: number | null): void {
    const previous = this.mutedTracks
    this.mutedTracks = soloTrack === null
      ? new Set(mutedTracks)
      : new Set(this.midi.tracks.map(track => track.index).filter(index => index !== soloTrack))

    if (!this.ctx || !this.synth) {
      return
    }

    this.synth.clearRoom()
    const restored = new Set<number>()
    for (const [track, bus] of this.trackGains) {
      const muted = this.mutedTracks.has(track)
      if (previous.has(track) === muted) {
        continue
      }
      bus.gain.setTargetAtTime(muted ? 0 : 1, this.ctx.currentTime, 0.012)
      if (muted) {
        this.synth.releaseTrack(track)
      } else {
        restored.add(track)
      }
    }

    if (this.playing && this.synth.hasDroppedNotes) {
      this.seek(this.getCurrentTime())
    } else if (this.playing && restored.size) {
      this.scheduleWindow(this.getCurrentTime(), restored)
    }
  }

  /** Start or resume playback. Returns true only if playback actually started. */
  async play(): Promise<boolean> {
    if (this.disposed || this.playing) {
      return this.playing
    }

    const token = ++this.playToken
    let ctx: AudioContext | null
    try {
      ctx = this.ensureContext()
      if (!ctx) {
        return false
      }
      if (ctx.state === 'suspended') {
        await ctx.resume()
      }
    } catch {
      return false
    }

    // Re-check after async resume in case pause/stop/dispose/another play ran while suspended.
    if (this.disposed || token !== this.playToken || this.ctx !== ctx) {
      return false
    }

    if (this.offsetSec >= Math.max(0, this.midi.durationSec - 0.02)) {
      this.offsetSec = 0
    }

    this.applyMasterGain()
    this.playing = true
    this.seek(this.offsetSec)
    return true
  }

  pause(): void {
    this.playToken += 1

    if (!this.playing) {
      return
    }

    this.offsetSec = this.getCurrentTime()
    this.stopSchedulerAndVoices()
    this.playing = false
  }

  stop(): void {
    this.playToken += 1
    this.stopSchedulerAndVoices()
    this.playing = false
    this.offsetSec = 0
    this.nextNoteIndex = 0
  }

  seek(seconds: number): void {
    this.stopSchedulerAndVoices()
    this.offsetSec = Math.min(this.midi.durationSec, Math.max(0, seconds))

    if (this.playing && this.ctx) {
      this.nextNoteIndex = firstNoteIndexAfter(this.midi.notes, this.maxNoteDur, this.offsetSec)
      this.startCtxTime = this.ctx.currentTime - this.offsetSec
      this.scheduleWindow(this.offsetSec)
      this.timer = window.setInterval(() => this.scheduleWindow(), SCHEDULER_INTERVAL_MS)
    }
  }

  dispose(): void {
    this.disposed = true
    this.stop()
    this.trackGains.clear()
    this.synth = null

    if (this.ctx) {
      const ctx = this.ctx
      this.ctx = null
      this.masterGain = null
      void ctx.close().catch(() => undefined)
    }
  }

  private ensureContext(): AudioContext | null {
    if (this.disposed) {
      return null
    }

    if (this.ctx) {
      return this.ctx
    }

    const AudioCtx =
      window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext

    if (!AudioCtx) {
      return null
    }

    const ctx = new AudioCtx()
    try {
      this.initializeGraph(ctx)
    } catch (error) {
      void ctx.close().catch(() => undefined)
      throw error
    }
    this.ctx = ctx
    return ctx
  }

  private initializeGraph(ctx: AudioContext): void {
    const compressor = ctx.createDynamicsCompressor()
    compressor.threshold.value = -14
    compressor.knee.value = 18
    compressor.ratio.value = 6
    compressor.attack.value = 0.004
    compressor.release.value = 0.16

    const masterGain = ctx.createGain()
    masterGain.gain.value = this.muted ? 0 : MASTER_VOLUME
    compressor.connect(masterGain)
    masterGain.connect(ctx.destination)

    this.synth = new MidiSynth(ctx, compressor)
    this.masterGain = masterGain
  }

  private getTrackBus(trackIndex: number): GainNode {
    const existing = this.trackGains.get(trackIndex)

    if (existing) {
      return existing
    }

    const ctx = this.ctx!
    const gain = ctx.createGain()
    gain.gain.value = this.mutedTracks.has(trackIndex) ? 0 : 1
    gain.connect(this.synth!.input)
    this.trackGains.set(trackIndex, gain)
    return gain
  }

  private applyMasterGain(): void {
    if (!this.masterGain || !this.ctx) {
      return
    }

    this.masterGain.gain.setTargetAtTime(this.muted ? 0 : MASTER_VOLUME, this.ctx.currentTime, 0.012)
  }

  private stopScheduler(): void {
    if (this.timer !== null) {
      window.clearInterval(this.timer)
      this.timer = null
    }
  }

  private stopSchedulerAndVoices(): void {
    this.stopScheduler()
    this.synth?.stop()
  }

  private scheduleWindow(cursor?: number, restored?: Set<number>): void {
    if (!this.playing || this.disposed || !this.ctx || !this.synth) {
      return
    }

    const now = this.ctx.currentTime
    const songTime = cursor ?? (now - this.startCtxTime)
    const horizon = songTime + LOOKAHEAD_SEC
    const notes = this.midi.notes

    let index = restored ? firstNoteIndexAfter(notes, this.maxNoteDur, songTime) : this.nextNoteIndex
    const limit = restored ? this.nextNoteIndex : notes.length

    while (index < limit) {
      const note = notes[index]!
      if (note.startSec > horizon) {
        break
      }
      index += 1
      if (restored && !restored.has(note.track)) {
        continue
      }

      const age = Math.max(0, songTime - note.startSec)
      if (age > 0 && (note.channel === 9 || soundingEnd(note) <= songTime)) {
        continue
      }

      const bus = this.getTrackBus(note.track)
      if (!this.mutedTracks.has(note.track)) {
        const when = Math.max(now + 0.003, this.startCtxTime + note.startSec)
        this.synth.schedule(note, when, age, bus)
      }
    }

    this.synth.advance(now, now + LOOKAHEAD_SEC)
    if (restored) {
      return
    }
    this.nextNoteIndex = index

    // Let the last note and its room tail decay naturally until the next transport action.
    if (songTime >= this.midi.durationSec + 0.08) {
      this.stopScheduler()
      this.playing = false
      this.offsetSec = 0
      this.onEnded?.()
    }
  }
}
