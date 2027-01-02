import { MidiAutomation } from './midi-controls'
import { type ParsedMidiNote, soundingEnd } from './midi-parser'
import { stringModes } from './midi-strings'
import { type Tone, voiceForProgram } from './midi-voices'

const FLOOR = 0.00001
const MAX_SOURCES = 256
const STRING_CACHE_SIZE = 32
const MAX_SOURCES_PER_NOTE = 6
const TOMS = new Map([
  [41, 88],
  [43, 104],
  [45, 124],
  [47, 147],
  [48, 175],
  [50, 208]
])
const CYMBALS = new Set([49, 51, 52, 53, 55, 57, 59])

/** Short stereo reflections and a damped, diffuse tail synthesized once per context. */
function roomImpulse(ctx: BaseAudioContext): AudioBuffer {
  const rate = ctx.sampleRate
  const impulse = ctx.createBuffer(2, Math.ceil(rate * 1.34), rate)
  for (let side = 0; side < 2; side++) {
    const out = impulse.getChannelData(side)
    let previous = 0
    for (let i = Math.floor(rate * 0.022); i < out.length; i++) {
      previous = previous * 0.84 + (Math.random() * 2 - 1) * 0.16
      out[i] = previous * Math.exp((-5.1 * i) / rate) * (0.024 * Math.sqrt(44100 / rate))
    }
    out[Math.round(rate * (side ? 0.017 : 0.012))] = 0.09
    out[Math.round(rate * (side ? 0.029 : 0.037))] = -0.065
  }
  return impulse
}

export class MidiSynth {
  readonly input: GainNode
  private readonly noise: AudioBuffer
  private readonly impulse: AudioBuffer
  private readonly strings = new Map<number, AudioBuffer>()
  private readonly waves = new Map<Tone, PeriodicWave>()
  private readonly sources = new Map<AudioScheduledSourceNode, number>()
  private readonly fading = new Set<AudioScheduledSourceNode>()
  private limitedUntil = 0
  private readonly automation = new MidiAutomation()
  private schedulingTrack = 0
  private soundOffAt = Infinity
  private room: ConvolverNode | null = null

  constructor(
    private readonly ctx: AudioContext,
    private readonly output: AudioNode
  ) {
    this.input = ctx.createGain()
    this.input.connect(output)
    this.impulse = roomImpulse(ctx)
    this.noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate)
    const data = this.noise.getChannelData(0)
    for (let i = 0; i < data.length; i++) {
      data[i] = Math.random() * 2 - 1
    }
  }

  get hasDroppedNotes(): boolean {
    return this.limitedUntil > this.ctx.currentTime
  }

  stop(): void {
    this.limitedUntil = 0
    this.fading.clear()
    this.automation.clear()
    for (const source of this.sources.keys()) {
      source.stop()
    }
    this.sources.clear()
    this.clearRoom()
  }

  releaseTrack(track: number): void {
    this.automation.clear(track)
    for (const [source, owner] of this.sources) {
      if (owner === track && !this.fading.has(source)) {
        this.fading.add(source)
        source.stop(this.ctx.currentTime + 0.05)
      }
    }
  }

  advance(now: number, horizon: number): void {
    this.automation.advance(now, horizon)
  }

  clearRoom(): void {
    if (this.room) {
      this.input.disconnect(this.room)
      this.room.disconnect()
      this.room = null
    }
  }

  private start(source: AudioBufferSourceNode | OscillatorNode, when: number, end: number, offset = 0): void {
    const stopAt = Math.min(end + 0.005, this.soundOffAt)
    if (when >= stopAt) {
      return
    }
    this.sources.set(source, this.schedulingTrack)
    source.onended = () => {
      this.sources.delete(source)
      this.fading.delete(source)
    }
    if ('buffer' in source) {
      source.start(when, offset)
    } else {
      source.start(when)
    }
    source.stop(stopAt)
  }

  private waveform(tone: Tone): PeriodicWave {
    let wave = this.waves.get(tone)
    if (!wave) {
      const imag = new Float32Array([0, ...tone.partials])
      wave = this.ctx.createPeriodicWave(new Float32Array(imag.length), imag, { disableNormalization: true })
      this.waves.set(tone, wave)
    }
    return wave
  }

  private noteOutput(note: ParsedMidiNote, dest: AudioNode, when: number, age: number, duration: number): AudioNode {
    const { controls } = note
    const { tremolo, sweep } = voiceForProgram(note.program)
    const end = when + duration + 1.2
    const position = note.startSec + age
    let output = dest
    if (controls?.pan.length) {
      const balance = this.ctx.createStereoPanner()
      this.automation.add(note.track, balance.pan, controls.pan, position, when, end)
      balance.connect(output)
      output = balance
    }
    if (controls?.gain.length) {
      const level = this.ctx.createGain()
      this.automation.add(note.track, level.gain, controls.gain, position, when, end)
      level.connect(output)
      output = level
    }
    if (note.channel === 9) {
      return output
    }
    if (tremolo && duration > 0.15) {
      const amp = this.ctx.createGain()
      const lfo = this.ctx.createOscillator()
      lfo.frequency.value = tremolo.rate
      const depth = this.ctx.createGain()
      depth.gain.value = tremolo.depth
      lfo.connect(depth)
      depth.connect(amp.gain)
      amp.connect(output)
      output = amp
      this.start(lfo, when, end)
    }
    if (sweep) {
      const filter = this.ctx.createBiquadFilter()
      filter.type = 'lowpass'
      const hz = 440 * 2 ** ((note.pitch - 69) / 12)
      const cutoff = (n: number) => Math.min(12500, hz * n * (0.55 + note.velocity / 127))
      const apex = Math.min(sweep.rise, duration * 0.7)
      filter.frequency.setValueAtTime(cutoff(age > 0 ? sweep.end : sweep.start), when)
      if (age === 0) {
        filter.frequency.exponentialRampToValueAtTime(cutoff(sweep.peak), when + apex)
        filter.frequency.exponentialRampToValueAtTime(cutoff(sweep.end), when + apex + 0.34)
      }
      filter.connect(output)
      output = filter
    }
    return output
  }

  private stringAttack(note: ParsedMidiNote, hz: number, when: number, age: number, duration: number, dest: AudioNode) {
    const model = voiceForProgram(note.program).string
    if (!model || age >= 2 || hz > 4900) {
      return
    }

    const key = note.program * 128 + note.pitch
    let modes = this.strings.get(key)
    if (!modes) {
      modes = stringModes(this.ctx, model, hz)
      if (this.strings.size >= STRING_CACHE_SIZE) {
        this.strings.delete(this.strings.keys().next().value!)
      }
      this.strings.set(key, modes)
    }
    const source = this.ctx.createBufferSource()
    source.buffer = modes
    const brightness = this.ctx.createBiquadFilter()
    brightness.type = 'lowpass'
    const velocity = note.velocity / 127
    const cutoff = Math.min(9800, 3 * hz + 6800 * velocity ** 2)
    brightness.frequency.setValueAtTime(cutoff, when)
    brightness.frequency.exponentialRampToValueAtTime(Math.max(2 * hz, cutoff * 0.36), when + 0.22)
    const level = this.ctx.createGain()
    const peak = 0.17 * model.brightness * velocity ** 2
    level.gain.setValueAtTime(0, when)
    level.gain.linearRampToValueAtTime(peak, when + 0.003)
    level.gain.setValueAtTime(peak, when + duration)
    level.gain.exponentialRampToValueAtTime(FLOOR, when + duration + 0.4)
    source.connect(brightness)
    brightness.connect(level)
    level.connect(dest)
    if (note.controls) {
      this.automation.add(note.track, source.detune, note.controls.bend, note.startSec + age, when, when + duration + 0.4)
    }
    this.start(source, when, when + duration + 0.4, age)
  }

  schedule(note: ParsedMidiNote, when: number, age: number, dest: AudioNode): void {
    // Keep fading voices in the budget until an audible note needs their slots.
    if (this.sources.size + MAX_SOURCES_PER_NOTE > MAX_SOURCES) {
      for (const source of this.fading) {
        source.stop()
        this.sources.delete(source)
      }
      this.fading.clear()
      if (this.sources.size + MAX_SOURCES_PER_NOTE > MAX_SOURCES) {
        this.limitedUntil = Math.max(this.limitedUntil, when + soundingEnd(note) - note.startSec - age)
        return
      }
    }
    this.schedulingTrack = note.track
    this.soundOffAt = when + ((note.soundOffSec ?? Infinity) - note.startSec - age)
    if (!this.room) {
      this.room = this.ctx.createConvolver()
      this.room.normalize = false
      this.room.buffer = this.impulse
      this.input.connect(this.room)
      this.room.connect(this.output)
    }
    const duration = Math.max(0.025, soundingEnd(note) - note.startSec - age)
    const output = this.noteOutput(note, dest, when, age, duration)
    const velocity = note.velocity / 127
    if (note.channel === 9) {
      this.drum(note.pitch, velocity, when, output)
      return
    }

    const patch = voiceForProgram(note.program)
    const hz = 440 * 2 ** ((note.pitch - 69) / 12)
    const peak = 0.17 * velocity ** 1.46
    this.stringAttack(note, hz, when, age, duration, output)
    const pan = Math.max(-0.24, Math.min(0.24, (note.pitch - 60) / 90))

    for (const tone of patch.tones) {
      const frequency = hz * (tone.ratio ?? 1)
      if (frequency >= this.ctx.sampleRate / 2) {
        continue
      }
      const osc = this.ctx.createOscillator()
      osc.setPeriodicWave(this.waveform(tone))
      osc.frequency.setValueAtTime(frequency, when)
      const end = when + duration + tone.release
      if (note.controls) {
        this.automation.add(note.track, osc.detune, note.controls.bend, note.startSec + age, when, end)
      }
      if (patch.fm) {
        const { ratio, depth, decay } = patch.fm
        this.modulate(osc.frequency, hz * ratio, hz * depth * velocity ** 2, decay, age, when, end, note)
      }
      if (tone.vibrato && age + duration > 0.12) {
        this.vibrato(osc.detune, tone.vibrato, when, end, age)
      }
      const gain = this.ctx.createGain()
      const panner = this.ctx.createStereoPanner()
      panner.pan.value = pan + (tone.pan ?? 0)
      this.envelope(gain.gain, tone, peak * (tone.bright ? velocity : 1), when, duration, age)
      osc.connect(gain)
      gain.connect(panner)
      panner.connect(output)
      this.start(osc, when, end)
    }

    if (patch.noise && age === 0) {
      const { frequency, gain, duration: length } = patch.noise
      this.burst(output, when, frequency, peak * velocity * gain, length)
    }
  }

  private envelope(param: AudioParam, tone: Tone, peak: number, when: number, duration: number, age: number): void {
    const attack = Math.min(tone.attack, (duration + age) / 2)
    const level = (t: number) => {
      const phase = Math.max(0, Math.min(1, (t - attack) / tone.decay))
      return Math.max(FLOOR, peak * tone.sustain ** phase)
    }
    const rise = Math.min(duration, Math.max(0.002, attack - age))
    const decayEnd = Math.min(duration, attack + tone.decay - age)
    param.setValueAtTime(0, when)
    param.linearRampToValueAtTime(level(age + rise), when + rise)
    if (decayEnd > rise) {
      param.exponentialRampToValueAtTime(level(age + decayEnd), when + decayEnd)
    }
    if (decayEnd < duration) {
      param.setValueAtTime(level(age + duration), when + duration)
    }
    param.exponentialRampToValueAtTime(FLOOR, when + duration + tone.release)
  }

  private modulate(
    target: AudioParam,
    rate: number,
    depth: number,
    decay: number,
    age: number,
    when: number,
    end: number,
    note: ParsedMidiNote
  ): void {
    if (age >= decay || rate >= this.ctx.sampleRate / 2) {
      return
    }
    const osc = this.ctx.createOscillator()
    const gain = this.ctx.createGain()
    osc.frequency.value = rate
    if (note.controls) {
      this.automation.add(note.track, osc.detune, note.controls.bend, note.startSec + age, when, Math.min(end, when + decay - age))
    }
    gain.gain.setValueAtTime(depth * 0.001 ** (age / decay), when)
    gain.gain.exponentialRampToValueAtTime(depth * 0.001, when + decay - age)
    osc.connect(gain)
    gain.connect(target)
    this.start(osc, when, Math.min(end, when + decay - age))
  }

  private vibrato(target: AudioParam, cents: number, when: number, end: number, age: number): void {
    const lfo = this.ctx.createOscillator()
    const depth = this.ctx.createGain()
    lfo.frequency.value = 4.8 + cents * 0.06
    depth.gain.setValueAtTime(0, when + Math.max(0, 0.12 - age))
    depth.gain.linearRampToValueAtTime(cents, when + Math.max(0.03, 0.39 - age))
    lfo.connect(depth)
    depth.connect(target)
    this.start(lfo, when, end)
  }

  private burst(
    dest: AudioNode,
    when: number,
    frequency: number,
    gain: number,
    length: number,
    highpass = false
  ): void {
    const source = this.ctx.createBufferSource()
    source.buffer = this.noise
    source.playbackRate.value = 0.95 + Math.random() * 0.1
    const filter = this.ctx.createBiquadFilter()
    filter.type = highpass ? 'highpass' : 'bandpass'
    filter.frequency.value = frequency
    const env = this.ctx.createGain()
    env.gain.setValueAtTime(0, when)
    env.gain.linearRampToValueAtTime(gain, when + 0.001)
    env.gain.exponentialRampToValueAtTime(FLOOR, when + length)
    source.connect(filter)
    filter.connect(env)
    env.connect(dest)
    this.start(source, when, when + length)
  }

  private drum(pitch: number, velocity: number, when: number, dest: AudioNode): void {
    const strike = (start: number, fundamental: number, gain: number, decay: number) => {
      const osc = this.ctx.createOscillator()
      const env = this.ctx.createGain()
      osc.frequency.setValueAtTime(start, when)
      osc.frequency.exponentialRampToValueAtTime(fundamental, when + (pitch <= 36 ? 0.026 : 0.046))
      env.gain.setValueAtTime(gain * velocity, when)
      env.gain.exponentialRampToValueAtTime(FLOOR, when + decay)
      osc.connect(env)
      env.connect(dest)
      this.start(osc, when, when + decay)
    }
    if (pitch === 35 || pitch === 36) {
      strike(137, pitch === 35 ? 44 : 53, 0.44, 0.71)
      this.burst(dest, when, 2700, velocity * 0.18, 0.032)
    } else if (pitch === 38 || pitch === 40) {
      strike(246, pitch === 38 ? 182 : 205, 0.245, 0.29)
      this.burst(dest, when, 2150, velocity * 0.32, 0.4)
      this.burst(dest, when + 0.007, 5600, velocity * 0.12, 0.25, true)
    } else if (pitch === 39) {
      this.burst(dest, when, 1500, velocity * 0.36, 0.05)
      this.burst(dest, when + 0.011, 1700, velocity * 0.29, 0.05)
      this.burst(dest, when + 0.024, 1400, velocity * 0.36, 0.32)
    } else if (pitch === 42 || pitch === 44 || pitch === 46 || CYMBALS.has(pitch)) {
      const cymbal = CYMBALS.has(pitch)
      this.burst(dest, when, cymbal ? 5200 : 7500, velocity * 0.19, cymbal ? 0.86 : pitch === 46 ? 0.54 : 0.13, true)
    } else if (TOMS.has(pitch)) {
      const fundamental = TOMS.get(pitch)!
      strike(fundamental * 1.4, fundamental, 0.27, 0.48)
    } else {
      const hz = pitch === 56 ? 540 : 185 + (pitch % 16) * 26
      strike(hz * 1.06, hz, 0.18, 0.19)
      strike(hz * 1.51, hz * 1.48, 0.11, 0.11)
    }
  }
}
