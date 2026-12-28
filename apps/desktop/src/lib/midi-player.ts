import type { ParsedMidiFile, ParsedMidiNote } from './midi-parser'

/** A small lookahead keeps Web Audio scheduling independent of the length of the score. */
export class MidiWebAudioPlayer {
  private readonly ctx = new AudioContext()
  private readonly voices = new Set<OscillatorNode>()
  private offset = 0
  private start = 0
  private next = 0
  private timer?: number
  private disposed = false

  constructor(
    private readonly midi: ParsedMidiFile,
    private readonly options: { onEnded: () => void }
  ) {}

  getCurrentTime() {
    return this.timer === undefined ? this.offset : Math.min(this.ctx.currentTime - this.start, this.midi.durationSec)
  }

  async play() {
    await this.ctx.resume()
    if (this.disposed) {
      return false
    }
    if (this.offset >= this.midi.durationSec) {
      this.offset = 0
    }
    this.timer = window.setInterval(() => this.schedule(), 40)
    this.seek(this.offset)
    return true
  }

  pause() {
    this.offset = this.getCurrentTime()
    window.clearInterval(this.timer)
    this.timer = undefined
    this.silence()
  }

  seek(seconds: number) {
    this.silence()
    this.offset = seconds
    this.start = this.ctx.currentTime - seconds
    this.next = 0
    if (this.timer !== undefined) {
      this.schedule()
    }
  }

  dispose() {
    this.disposed = true
    this.pause()
    void this.ctx.close()
  }

  private silence() {
    for (const voice of this.voices) {
      voice.stop()
    }
    this.voices.clear()
  }

  private schedule() {
    const now = this.getCurrentTime()
    if (now >= this.midi.durationSec) {
      this.pause()
      this.options.onEnded()
      return
    }
    while (this.next < this.midi.notes.length && this.midi.notes[this.next].startSec <= now + 0.15) {
      const note = this.midi.notes[this.next++]
      if (note.endSec > now && this.voices.size < 64) {
        this.sound(note, now)
      }
    }
  }

  private sound(note: ParsedMidiNote, now: number) {
    const when = this.start + Math.max(now, note.startSec)
    const end = this.start + note.endSec
    const voice = this.ctx.createOscillator()
    const gain = this.ctx.createGain()
    voice.frequency.value = 440 * 2 ** ((note.pitch - 69) / 12)
    gain.gain.setValueAtTime(0, when)
    gain.gain.linearRampToValueAtTime((0.08 * note.velocity) / 127, Math.min(when + 0.008, end))
    gain.gain.setTargetAtTime(0, end, 0.012)
    voice.connect(gain).connect(this.ctx.destination)
    voice.onended = () => this.voices.delete(voice)
    this.voices.add(voice)
    voice.start(when)
    voice.stop(end + 0.06)
  }
}
